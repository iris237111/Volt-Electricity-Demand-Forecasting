import numpy as np

# 1. Charger les cartes
d = np.load("data/windows_24h.npz")
X_train, y_train = d["X_train"], d["y_train"]
X_val, y_val, W_val = d["X_val"], d["y_val"], d["W_val"]
X_test, y_test, W_test = d["X_test"], d["y_test"], d["W_test"]
vmin, vmax = float(d["vmin"]), float(d["vmax"])

# 2. Remettre les valeurs en MW (pour avoir des erreurs lisibles)
def to_mw(v):
    return v.astype("float64") * (vmax - vmin) + vmin

# 3. Les 3 mesures d'erreur (sur les 24 heures prédites)
def scores(y_true, y_pred):
    a, p = to_mw(y_true), to_mw(y_pred)
    mae = np.mean(np.abs(a - p))
    rmse = np.sqrt(np.mean((a - p) ** 2))
    mape = np.mean(np.abs((a - p) / a)) * 100
    return mae, rmse, mape

# 4. Baseline 1 : "demain = aujourd'hui" (les 24 dernières heures répétées)
def pred_yesterday(X, W):
    return X[:, :, 0]

# 5. Baseline 2 : "demain = même jour la semaine dernière"
def pred_last_week(X, W):
    return W

# 6. Baseline 3 : régression linéaire (24 heures -> 24 heures)
def add_one(X):
    flat = X[:, :, 0].astype("float64")
    return np.hstack([flat, np.ones((len(flat), 1))])

coef, *_ = np.linalg.lstsq(add_one(X_train), y_train.astype("float64"), rcond=None)
def pred_linear(X, W):
    return add_one(X) @ coef

# 7. Résultats
models = {
    "Demain = aujourd'hui": pred_yesterday,
    "Même jour sem. dernière": pred_last_week,
    "Régression linéaire": pred_linear,
}
print(f"{'Modèle':<26}{'Jeu':<12}{'MAE (MW)':>10}{'RMSE (MW)':>12}{'MAPE (%)':>10}")
for name, f in models.items():
    for jeu, X, W, y in [("Validation", X_val, W_val, y_val), ("Test", X_test, W_test, y_test)]:
        mae, rmse, mape = scores(y, f(X, W))
        print(f"{name:<26}{jeu:<12}{mae:>10.0f}{rmse:>12.0f}{mape:>10.2f}")

# 8. L'erreur grandit-elle quand on prédit plus loin ? (régression linéaire, test)
pred = to_mw(pred_linear(X_test, W_test))
real = to_mw(y_test)
mae_h = np.mean(np.abs(real - pred), axis=0)
print("\nRégression linéaire, MAE sur le test selon l'heure prédite :")
for h in [1, 6, 12, 18, 24]:
    print(f"  heure +{h:<3}: {mae_h[h - 1]:.0f} MW")