from pathlib import Path
import os

import numpy as np
import pandas as pd
from flask import Flask, jsonify, request

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
try:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except ImportError:
    pass
app = Flask(__name__)


def load_dataset():
    series = np.load(DATA / "series_v2.npz")
    frame = pd.read_csv(DATA / "PJME_hourly.csv", parse_dates=["Datetime"])
    frame = frame.sort_values("Datetime").drop_duplicates("Datetime", keep="first")
    frame = frame.set_index("Datetime").asfreq("h")
    frame["PJME_MW"] = frame["PJME_MW"].interpolate()
    timestamps = frame.index
    test_t = series["test_t"]
    models = {}
    for key, filename, label in [
        ("lstm", "pred_lstm_v3.npz", "LSTM v3"),
        ("gru", "pred_gru_v3.npz", "GRU v3"),
        ("cnn", "pred_cnn_v3.npz", "CNN v3"),
    ]:
        path = DATA / filename
        if path.exists():
            models[key] = {"label": label, "pred": np.load(path)["pred_test"]}
    if not models:
        raise FileNotFoundError("Aucun fichier de prévisions *_v3.npz trouvé dans data/")
    return series, frame, timestamps, test_t, models


SERIES, FRAME, TIMESTAMPS, TEST_T, MODELS = load_dataset()
V_MIN, V_MAX = float(SERIES["vmin"]), float(SERIES["vmax"])
ACTUAL = FRAME["PJME_MW"].to_numpy()


def mw(values):
    return np.asarray(values, dtype=float) * (V_MAX - V_MIN) + V_MIN


def metrics(actual, predicted):
    actual, predicted = np.asarray(actual), np.asarray(predicted)
    return {
        "mae": round(float(np.mean(np.abs(actual - predicted))), 1),
        "rmse": round(float(np.sqrt(np.mean((actual - predicted) ** 2))), 1),
        "mape": round(float(np.mean(np.abs((actual - predicted) / np.maximum(np.abs(actual), 1))) * 100), 2),
    }


@app.get("/api/health")
def health():
    return jsonify({"status": "ok", "models": list(MODELS), "liveConfigured": True})


@app.get("/api/overview")
def overview():
    options = []
    for i, t in enumerate(TEST_T):
        stamp = TIMESTAMPS[int(t)]
        if stamp.hour == 0:
            options.append({"value": stamp.strftime("%Y-%m-%d"), "label": stamp.strftime("%d/%m/%Y")})
    selected_model = MODELS.get("gru", next(iter(MODELS.values())))
    pred = mw(selected_model["pred"])
    truth = mw(SERIES["values"][TEST_T[:, None] + np.arange(24)])
    return jsonify({
        "models": [{"id": key, "label": model["label"]} for key, model in MODELS.items()],
        "dates": options,
        "defaultDate": options[-1]["value"] if options else "",
        "metrics": metrics(truth, pred),
        "liveConfigured": True,
        "dataset": {"from": TIMESTAMPS[0].strftime("%Y-%m-%d"), "to": TIMESTAMPS[-1].strftime("%Y-%m-%d"), "points": len(FRAME)},
    })


@app.get("/api/forecast")
def forecast():
    date = request.args.get("date", "")
    model_key = request.args.get("model", "gru")
    if model_key not in MODELS:
        return jsonify({"error": "Modèle indisponible"}), 400
    matches = np.flatnonzero(np.array([TIMESTAMPS[int(t)].strftime("%Y-%m-%d") == date for t in TEST_T]))
    if not len(matches):
        return jsonify({"error": "Aucune prévision disponible pour cette date"}), 404
    i = int(matches[0])
    t = int(TEST_T[i])
    hours = np.arange(24)
    observed = ACTUAL[t:t + 24]
    predicted = mw(MODELS[model_key]["pred"][i])
    last_day = ACTUAL[t - 24:t]
    last_week = ACTUAL[t - 168:t - 144]
    points = []
    for h in hours:
        stamp = TIMESTAMPS[t + h]
        points.append({
            "hour": stamp.strftime("%H:%M"),
            "forecast": round(float(predicted[h]), 1),
            "actual": round(float(observed[h]), 1),
            "previousDay": round(float(last_day[h]), 1),
            "previousWeek": round(float(last_week[h]), 1),
        })
    return jsonify({
        "date": date,
        "model": MODELS[model_key]["label"],
        "points": points,
        "metrics": metrics(observed, predicted),
        "peak": {"hour": points[int(np.argmax(predicted))]["hour"], "value": round(float(np.max(predicted)), 1)},
    })


@app.get("/api/live-forecast")
def live_forecast():
    model_key = request.args.get("model", "gru").lower()
    try:
        from live_forecast import predict_live
        return jsonify(predict_live(model_key))
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except ModuleNotFoundError as exc:
        missing = exc.name or "module"
        return jsonify({"error": f"Dépendance manquante ({missing}). Installe les dépendances backend et redémarre Flask."}), 503
    except RuntimeError as exc:
        return jsonify({"error": str(exc)}), 503
    except Exception:
        app.logger.exception("Échec de la prévision PJM en direct")
        return jsonify({"error": "La prévision en direct a échoué. Consulte le terminal Flask pour le détail."}), 500


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
