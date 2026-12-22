"""Public PJM Data Viewer ingestion and inference with the project's v3 models."""

from functools import lru_cache
import json
import os
from pathlib import Path
import urllib.error
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
PJM_ENDPOINT = "https://dataviewer.pjm.com/dataviewer/rest/public/data/load"
PJM_AREA = os.getenv("PJM_LOAD_AREA", "Mid-Atlantic Region")
LOCAL_TZ = "America/New_York"


def _calendar(index):
    index = pd.DatetimeIndex(index)
    hour = index.hour.to_numpy()
    dow = index.dayofweek.to_numpy()
    month = index.month.to_numpy()
    return np.column_stack([
        np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24),
        np.sin(2 * np.pi * dow / 7), np.cos(2 * np.pi * dow / 7),
        np.sin(2 * np.pi * (month - 1) / 12), np.cos(2 * np.pi * (month - 1) / 12),
        (dow >= 5).astype(float),
    ]).astype("float32")


def _fetch_latest_load():
    params = {"area": PJM_AREA, "timeframe": "HR72"}
    url = PJM_ENDPOINT + "?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={
        "Accept": "application/json",
        "User-Agent": "Volt-PJM-forecast/1.0",
    })
    try:
        with urllib.request.urlopen(req, timeout=25) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"PJM a répondu avec le code HTTP {exc.code}.") from exc
    except (urllib.error.URLError, TimeoutError) as exc:
        raise RuntimeError("Impossible de joindre l'API PJM. Vérifie la connexion Internet.") from exc

    series = next((item for item in payload.get("series", []) if item.get("name") == "Instantaneous"), None)
    if not series or not series.get("data"):
        raise RuntimeError("Le Data Viewer PJM n'a renvoyé aucune mesure instantanée pour cette zone.")
    frame = pd.DataFrame(series["data"]).rename(columns={"x": "timestamp_ms", "y": "load_mw"})
    frame["timestamp"] = pd.to_datetime(frame["timestamp_ms"], unit="ms", utc=True, errors="coerce")
    frame["load_mw"] = pd.to_numeric(frame["load_mw"], errors="coerce")
    frame = frame.dropna(subset=["timestamp", "load_mw"])
    if frame.empty:
        raise RuntimeError("Les mesures PJM reçues ne contiennent pas de valeurs exploitables.")

    # PJM's guest Data Viewer provides 5-minute instantaneous values over 72 h.
    frame = frame.set_index("timestamp").sort_index()
    last_reading = frame.index[-1]
    last_load_mw = float(frame["load_mw"].iloc[-1])
    hourly_utc = frame["load_mw"].resample("1h").mean()
    current_hour_utc = pd.Timestamp.now(tz="UTC").floor("h")
    # The latest partial hour represents the latest observed demand.
    hourly_utc = hourly_utc[hourly_utc.index <= current_hour_utc]
    hourly_local = hourly_utc.tz_convert(LOCAL_TZ).tz_localize(None)
    hourly_local = hourly_local[~hourly_local.index.duplicated(keep="first")]
    hourly = hourly_local.asfreq("h").interpolate(limit=2, limit_direction="both")
    if len(hourly) < 72 or hourly.tail(72).isna().any():
        raise RuntimeError("Le flux public PJM doit fournir 72 heures de mesures récentes pour calculer la prévision.")
    latest = hourly.index[-1]
    reading_local = last_reading.tz_convert(LOCAL_TZ).tz_localize(None)
    age = pd.Timestamp.now(tz=LOCAL_TZ).tz_localize(None) - reading_local
    if age > pd.Timedelta(minutes=30):
        raise RuntimeError(f"La dernière mesure publique PJM date de {reading_local:%d/%m/%Y %H:%M}; le flux est trop ancien pour une prévision live.")
    return hourly.tail(72), latest, reading_local, last_load_mw


@lru_cache(maxsize=1)
def _linear_baseline_coef():
    """Rebuild the same v2 linear baseline used as the neural model's anchor."""
    series = np.load(DATA / "series_v2.npz")
    values, cal, t = series["values"], series["cal"], series["train_t"]
    past = t[:, None] + np.arange(-24, 0)
    week = t[:, None] + np.arange(-168, -144)
    future = t[:, None] + np.arange(0, 24)
    features = np.hstack([values[past], values[week], cal[future].reshape(len(t), -1)])
    features = np.hstack([features, np.ones((len(t), 1), dtype=features.dtype)]).astype("float64")
    targets = values[future].astype("float64")
    coef, *_ = np.linalg.lstsq(features, targets, rcond=None)
    return coef


def _make_model(kind):
    import torch
    from torch import nn

    class Encoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.kind = kind.upper()
            if self.kind == "LSTM":
                self.rnn = nn.LSTM(8, 64, batch_first=True)
            elif self.kind == "GRU":
                self.rnn = nn.GRU(8, 64, batch_first=True)
            else:
                self.conv = nn.Sequential(
                    nn.Conv1d(8, 32, kernel_size=3, padding=1), nn.ReLU(),
                    nn.Conv1d(32, 32, kernel_size=3, padding=1), nn.ReLU(),
                )
                self.fc = nn.Sequential(nn.Linear(32 * 24, 64), nn.ReLU())

        def forward(self, x):
            if self.kind == "LSTM":
                _, (hidden, _) = self.rnn(x)
                return hidden[-1]
            if self.kind == "GRU":
                _, hidden = self.rnn(x)
                return hidden[-1]
            return self.fc(self.conv(x.transpose(1, 2)).flatten(1))

    class Corrector(nn.Module):
        def __init__(self):
            super().__init__()
            self.enc = Encoder()
            self.head = nn.Sequential(
                nn.Linear(64 + 24 + 24 + 24 * 7, 128), nn.ReLU(), nn.Dropout(0.1), nn.Linear(128, 24)
            )

        def forward(self, x_seq, load, week, cal, base):
            encoded = self.enc(x_seq)
            extra = torch.cat([load, week, cal.flatten(1)], dim=1)
            return base + self.head(torch.cat([encoded, extra], dim=1))

    model = Corrector().cpu()
    weights = torch.load(DATA / f"{kind.lower()}_v3_best.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(weights)
    model.eval()
    return model


@lru_cache(maxsize=3)
def _loaded_model(kind):
    return _make_model(kind)


def predict_live(model_key="gru"):
    if model_key not in {"lstm", "gru", "cnn"}:
        raise ValueError("Modèle invalide. Choisis LSTM, GRU ou CNN.")
    checkpoint = DATA / f"{model_key}_v3_best.pt"
    if not checkpoint.exists():
        raise RuntimeError(f"Le checkpoint {checkpoint.name} n'existe pas.")

    history, last_timestamp, last_reading, last_load_mw = _fetch_latest_load()
    series = np.load(DATA / "series_v2.npz")
    vmin, vmax = float(series["vmin"]), float(series["vmax"])
    normalized = ((history.to_numpy(dtype="float32") - vmin) / (vmax - vmin)).astype("float32")
    future_index = pd.date_range(last_timestamp + pd.Timedelta(hours=1), periods=24, freq="h")
    past_index = history.index[-24:]
    load = normalized[-24:][None, :]
    # The public chart exposes at most 72 hours. Use the matching weekday profile
    # from 72 hours earlier as a clearly documented proxy for the 7-day lag.
    week = normalized[-72:-48][None, :]
    future_cal = _calendar(future_index)[None, :, :]
    x_seq = np.concatenate([normalized[-24:, None], _calendar(past_index)], axis=1)[None, :, :]
    features = np.hstack([load, week, future_cal.reshape(1, -1), np.ones((1, 1))])
    base = (features @ _linear_baseline_coef()).astype("float32")

    import torch
    model = _loaded_model(model_key)
    with torch.no_grad():
        prediction = model(
            torch.from_numpy(x_seq), torch.from_numpy(load), torch.from_numpy(week),
            torch.from_numpy(future_cal), torch.from_numpy(base),
        ).numpy()[0]
    predicted_mw = np.clip(prediction * (vmax - vmin) + vmin, 0, None)
    points = [{
        "hour": stamp.strftime("%H:%M"),
        "timestamp": stamp.isoformat(),
        "forecast": round(float(value), 1),
        "actual": None,
    } for stamp, value in zip(future_index, predicted_mw)]
    peak = int(np.argmax(predicted_mw))
    return {
        "mode": "live",
        "date": future_index[0].strftime("%Y-%m-%d"),
        "model": f"{model_key.upper()} v3",
        "source": "PJM Data Viewer public · Instantaneous Load",
        "area": PJM_AREA,
        "weeklyLagProxyHours": 72,
        "modelScaleMax": vmax,
        "lastObserved": last_reading.isoformat(),
        "lastObservedLabel": last_reading.strftime("%d/%m/%Y à %H:%M"),
        "lastObservedMW": round(last_load_mw, 1),
        "forecastStarts": future_index[0].isoformat(),
        "points": points,
        "metrics": None,
        "peak": {"hour": points[peak]["hour"], "value": round(float(predicted_mw[peak]), 1)},
    }
