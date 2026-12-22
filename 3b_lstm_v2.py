import os
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.makedirs("figures", exist_ok=True)

# ---------- 1. Réglages ----------
HIDDEN = 64          # taille de la "mémoire" du LSTM
BATCH = 256          # nombre de cartes vues avant chaque mise à jour
LR = 0.001           # vitesse d'apprentissage
EPOCHS = 30          # nombre maximum de tours
PATIENCE = 4         # arrêt si la validation ne progresse plus 4 fois de suite

# ---------- 2. Charger la série et construire les cartes ----------
d = np.load("data/series_v2.npz")
values, cal = d["values"], d["cal"]
vmin, vmax = float(d["vmin"]), float(d["vmax"])

def build(t):
    """t = première heure à prédire pour chaque carte."""
    past = t[:, None] + np.arange(-24, 0)       # les 24 heures avant
    fut = t[:, None] + np.arange(0, 24)         # les 24 heures à prédire
    week = t[:, None] + np.arange(-168, -144)   # les mêmes heures, il y a 7 jours
    load = values[past]                                        # (n, 24)
    X_seq = np.concatenate([load[..., None], cal[past]], axis=2)  # (n, 24, 8)
    W = values[week]                                           # (n, 24)
    C = cal[fut]                                               # (n, 24, 7)
    y = values[fut]                                            # (n, 24)
    return load, X_seq, W, C, y

train = build(d["train_t"])
val = build(d["val_t"])
test = build(d["test_t"])
print("Cartes :", len(train[0]), "train |", len(val[0]), "validation |", len(test[0]), "test")

def to_mw(v):
    return np.asarray(v, dtype="float64") * (vmax - vmin) + vmin

def scores(y_true, y_pred):
    a, p = to_mw(y_true), to_mw(y_pred)
    mae = np.mean(np.abs(a - p))
    rmse = np.sqrt(np.mean((a - p) ** 2))
    mape = np.mean(np.abs((a - p) / a)) * 100
    return mae, rmse, mape

# ---------- 3. Régressions linéaires pour comparer ----------
#   v1 : seulement les 24 dernières heures (comme avant)
#   v2 : les MÊMES informations que le LSTM v2 (juste pour que la comparaison soit juste)
def lin_features(pack, version):
    load, X_seq, W, C, y = pack
    if version == 1:
        F = load
    else:
        F = np.hstack([load, W, C.reshape(len(load), -1)])
    return np.hstack([F, np.ones((len(F), 1), dtype=F.dtype)]).astype("float64")

lin = {}
for v in (1, 2):
    coef, *_ = np.linalg.lstsq(lin_features(train, v), train[4].astype("float64"), rcond=None)
    lin[v] = {"val": lin_features(val, v) @ coef, "test": lin_features(test, v) @ coef}
print("Régressions linéaires calculées")

# ---------- 4. Le modèle ----------
import torch
import torch.nn as nn

torch.manual_seed(42)
np.random.seed(42)

class LSTMv2(nn.Module):
    def __init__(self, n_in=8, hidden=64):
        super().__init__()
        self.lstm = nn.LSTM(input_size=n_in, hidden_size=hidden, batch_first=True)
        extra = 24 + 24 + 24 * 7          # 24 dernières valeurs + semaine dernière + calendrier de demain
        self.head = nn.Sequential(
            nn.Linear(hidden + extra, 128),
            nn.ReLU(),
            nn.Linear(128, 24),
        )
        self.skip = nn.Linear(extra, 24)  # un raccourci simple, comme une régression linéaire

    def forward(self, x_seq, load, w, c):
        _, (h, _) = self.lstm(x_seq)      # la mémoire après avoir lu les 24 heures
        extra = torch.cat([load, w, c.flatten(1)], dim=1)
        z = torch.cat([h[-1], extra], dim=1)
        return self.head(z) + self.skip(extra)

def to_torch(pack):
    load, X_seq, W, C, y = pack
    return [torch.tensor(a) for a in (X_seq, load, W, C, y)]

tr, va, te = to_torch(train), to_torch(val), to_torch(test)
model = LSTMv2(8, HIDDEN)
loss_fn = nn.MSELoss()
opt = torch.optim.Adam(model.parameters(), lr=LR)
print("Nombre de paramètres :", sum(p.numel() for p in model.parameters()))

def predict(data):
    x_seq, load, w, c, _ = data
    model.eval()
    outs = []
    with torch.no_grad():
        for i in range(0, len(x_seq), 1024):
            s = slice(i, i + 1024)
            outs.append(model(x_seq[s], load[s], w[s], c[s]))
    return torch.cat(outs)

# ---------- 5. Entraînement ----------
Xs, Ld, Wk, Cl, Y = tr
best_val, bad, best_state = float("inf"), 0, None
train_losses, val_losses = [], []
t0 = time.time()
for epoch in range(1, EPOCHS + 1):
    model.train()
    perm = torch.randperm(len(Xs))
    total = 0.0
    for i in range(0, len(Xs), BATCH):
        idx = perm[i:i + BATCH]
        opt.zero_grad()
        loss = loss_fn(model(Xs[idx], Ld[idx], Wk[idx], Cl[idx]), Y[idx])
        loss.backward()
        opt.step()
        total += loss.item() * len(idx)
    tr_loss = total / len(Xs)
    va_loss = loss_fn(predict(va), va[4]).item()
    train_losses.append(tr_loss)
    val_losses.append(va_loss)
    print(f"Tour {epoch:2d} | erreur train {tr_loss:.5f} | erreur validation {va_loss:.5f} | {time.time() - t0:.0f} s")
    if va_loss < best_val - 1e-6:
        best_val, bad = va_loss, 0
        best_state = {k: v.clone() for k, v in model.state_dict().items()}
    else:
        bad += 1
        if bad >= PATIENCE:
            print("Arrêt : la validation ne progresse plus.")
            break

model.load_state_dict(best_state)
torch.save(best_state, "data/lstm_v2_best.pt")

# ---------- 6. Résultats ----------
pred_val = predict(va).numpy()
pred_test = predict(te).numpy()
y_val, y_test = val[4], test[4]

rows = [
    ("Rég. linéaire v1", lin[1]["val"], lin[1]["test"]),
    ("Rég. linéaire v2", lin[2]["val"], lin[2]["test"]),
    ("LSTM v2", pred_val, pred_test),
]
print(f"\n{'Modèle':<20}{'Jeu':<12}{'MAE (MW)':>10}{'RMSE (MW)':>12}{'MAPE (%)':>10}")
for name, pv, pt in rows:
    for jeu, y, p in [("Validation", y_val, pv), ("Test", y_test, pt)]:
        mae, rmse, mape = scores(y, p)
        print(f"{name:<20}{jeu:<12}{mae:>10.0f}{rmse:>12.0f}{mape:>10.2f}")

real = to_mw(y_test)
mae_h = {name: np.mean(np.abs(real - to_mw(pt)), axis=0) for name, _, pt in rows}
print("\nMAE sur le test selon l'heure prédite :")
print(f"{'':<12}" + "".join(f"{name:>20}" for name, _, _ in rows))
for h in [1, 6, 12, 18, 24]:
    print(f"  heure +{h:<3}" + "".join(f"{mae_h[name][h - 1]:>17.0f} MW" for name, _, _ in rows))

# ---------- 7. Graphiques ----------
fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(range(1, len(train_losses) + 1), train_losses, label="Train")
ax.plot(range(1, len(val_losses) + 1), val_losses, label="Validation")
ax.set_xlabel("Tour"); ax.set_ylabel("Erreur (MSE)"); ax.set_title("LSTM v2 : courbe d'apprentissage"); ax.legend()
plt.tight_layout(); plt.savefig("figures/lstm_v2_apprentissage.png", dpi=150); plt.close()

fig, ax = plt.subplots(figsize=(8, 4))
for name, _, _ in rows:
    ax.plot(range(1, 25), mae_h[name], marker="o", label=name)
ax.set_xlabel("Heure prédite (+h)"); ax.set_ylabel("MAE (MW)"); ax.set_title("Erreur selon l'heure prédite (test)"); ax.legend()
plt.tight_layout(); plt.savefig("figures/lstm_v2_erreur_par_heure.png", dpi=150); plt.close()

fig, axes = plt.subplots(3, 1, figsize=(9, 9))
for ax, i in zip(axes, [100, 4000, 9000]):
    ax.plot(range(1, 25), to_mw(y_test[i]), label="Réel")
    ax.plot(range(1, 25), to_mw(pred_test[i]), label="LSTM v2")
    ax.plot(range(1, 25), to_mw(lin[2]["test"][i]), "--", label="Rég. linéaire v2")
    ax.set_title(f"Exemple de test n°{i}"); ax.set_ylabel("MW"); ax.legend()
axes[-1].set_xlabel("Heures de demain")
plt.tight_layout(); plt.savefig("figures/lstm_v2_exemples.png", dpi=150); plt.close()

np.savez("data/pred_lstm_v2.npz", pred_val=pred_val, pred_test=pred_test)
print("\nSauvegardé : data/lstm_v2_best.pt, data/pred_lstm_v2.npz, 3 graphiques dans figures/")