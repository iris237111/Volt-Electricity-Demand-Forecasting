import os
import time
import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

torch.manual_seed(42)
np.random.seed(42)
os.makedirs("figures", exist_ok=True)

# ---------- 1. Réglages (tu pourras les changer plus tard) ----------
HIDDEN = 64          # taille de la "mémoire" du LSTM
BATCH = 256          # nombre de cartes vues avant chaque mise à jour
LR = 0.001           # vitesse d'apprentissage
EPOCHS = 20          # nombre maximum de tours complets sur les cartes
PATIENCE = 3         # on s'arrête si la validation ne progresse plus 3 fois de suite

# ---------- 2. Charger les cartes ----------
d = np.load("data/windows_24h.npz")
X_train, y_train = d["X_train"], d["y_train"]
X_val, y_val = d["X_val"], d["y_val"]
X_test, y_test = d["X_test"], d["y_test"]
vmin, vmax = float(d["vmin"]), float(d["vmax"])

def to_mw(v):
    return np.asarray(v, dtype="float64") * (vmax - vmin) + vmin

def scores(y_true, y_pred):
    a, p = to_mw(y_true), to_mw(y_pred)
    mae = np.mean(np.abs(a - p))
    rmse = np.sqrt(np.mean((a - p) ** 2))
    mape = np.mean(np.abs((a - p) / a)) * 100
    return mae, rmse, mape

Xtr, ytr = torch.tensor(X_train), torch.tensor(y_train)
Xva, yva = torch.tensor(X_val), torch.tensor(y_val)
Xte = torch.tensor(X_test)

# ---------- 3. Le modèle ----------
class LSTMModel(nn.Module):
    def __init__(self, hidden=64):
        super().__init__()
        self.lstm = nn.LSTM(input_size=1, hidden_size=hidden, batch_first=True)
        self.out = nn.Linear(hidden, 24)      # 24 heures de demain

    def forward(self, x):
        _, (h, _) = self.lstm(x)              # h = la mémoire après avoir lu les 24 heures
        return self.out(h[-1])

model = LSTMModel(HIDDEN)
loss_fn = nn.MSELoss()
opt = torch.optim.Adam(model.parameters(), lr=LR)
print("Nombre de paramètres :", sum(p.numel() for p in model.parameters()))

# ---------- 4. Entraînement ----------
def predict(X):
    model.eval()
    outs = []
    with torch.no_grad():
        for i in range(0, len(X), 1024):
            outs.append(model(X[i:i + 1024]))
    return torch.cat(outs)

best_val, bad, best_state = float("inf"), 0, None
train_losses, val_losses = [], []
t0 = time.time()
for epoch in range(1, EPOCHS + 1):
    model.train()
    perm = torch.randperm(len(Xtr))
    total = 0.0
    for i in range(0, len(Xtr), BATCH):
        idx = perm[i:i + BATCH]
        opt.zero_grad()
        loss = loss_fn(model(Xtr[idx]), ytr[idx])
        loss.backward()
        opt.step()
        total += loss.item() * len(idx)
    tr = total / len(Xtr)
    va = loss_fn(predict(Xva), yva).item()
    train_losses.append(tr)
    val_losses.append(va)
    print(f"Tour {epoch:2d} | erreur train {tr:.5f} | erreur validation {va:.5f} | {time.time() - t0:.0f} s")
    if va < best_val - 1e-6:
        best_val, bad = va, 0
        best_state = {k: v.clone() for k, v in model.state_dict().items()}
    else:
        bad += 1
        if bad >= PATIENCE:
            print("Arrêt : la validation ne progresse plus.")
            break

model.load_state_dict(best_state)
torch.save(best_state, "data/lstm_best.pt")

# ---------- 5. Résultats ----------
pred_val = predict(Xva).numpy()
pred_test = predict(Xte).numpy()

# Régression linéaire, pour comparer
def add_one(X):
    flat = X[:, :, 0].astype("float64")
    return np.hstack([flat, np.ones((len(flat), 1))])
coef, *_ = np.linalg.lstsq(add_one(X_train), y_train.astype("float64"), rcond=None)
lin_val = add_one(X_val) @ coef
lin_test = add_one(X_test) @ coef

print(f"\n{'Modèle':<22}{'Jeu':<12}{'MAE (MW)':>10}{'RMSE (MW)':>12}{'MAPE (%)':>10}")
for name, pv, pt in [("Régression linéaire", lin_val, lin_test), ("LSTM", pred_val, pred_test)]:
    for jeu, y, p in [("Validation", y_val, pv), ("Test", y_test, pt)]:
        mae, rmse, mape = scores(y, p)
        print(f"{name:<22}{jeu:<12}{mae:>10.0f}{rmse:>12.0f}{mape:>10.2f}")

real = to_mw(y_test)
mae_lstm = np.mean(np.abs(real - to_mw(pred_test)), axis=0)
mae_lin = np.mean(np.abs(real - to_mw(lin_test)), axis=0)
print("\nMAE sur le test selon l'heure prédite :")
print(f"{'':<12}{'Rég. linéaire':>15}{'LSTM':>10}")
for h in [1, 6, 12, 18, 24]:
    print(f"  heure +{h:<3}{mae_lin[h - 1]:>12.0f} MW{mae_lstm[h - 1]:>7.0f} MW")

# ---------- 6. Graphiques ----------
fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(range(1, len(train_losses) + 1), train_losses, label="Train")
ax.plot(range(1, len(val_losses) + 1), val_losses, label="Validation")
ax.set_xlabel("Tour"); ax.set_ylabel("Erreur (MSE)"); ax.set_title("LSTM : courbe d'apprentissage"); ax.legend()
plt.tight_layout(); plt.savefig("figures/lstm_apprentissage.png", dpi=150); plt.close()

fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(range(1, 25), mae_lin, marker="o", label="Régression linéaire")
ax.plot(range(1, 25), mae_lstm, marker="o", label="LSTM")
ax.set_xlabel("Heure prédite (+h)"); ax.set_ylabel("MAE (MW)"); ax.set_title("Erreur selon l'heure prédite (test)"); ax.legend()
plt.tight_layout(); plt.savefig("figures/lstm_erreur_par_heure.png", dpi=150); plt.close()

fig, axes = plt.subplots(3, 1, figsize=(9, 9))
for ax, i in zip(axes, [100, 4000, 9000]):
    ax.plot(range(1, 25), to_mw(y_test[i]), label="Réel")
    ax.plot(range(1, 25), to_mw(pred_test[i]), label="LSTM")
    ax.plot(range(1, 25), to_mw(lin_test[i]), "--", label="Rég. linéaire")
    ax.set_title(f"Exemple de test n°{i}"); ax.set_ylabel("MW"); ax.legend()
axes[-1].set_xlabel("Heures de demain")
plt.tight_layout(); plt.savefig("figures/lstm_exemples.png", dpi=150); plt.close()

np.savez("data/pred_lstm.npz", pred_val=pred_val, pred_test=pred_test)
print("\nSauvegardé : data/lstm_best.pt, data/pred_lstm.npz, 3 graphiques dans figures/")