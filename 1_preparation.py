import pandas as pd
import numpy as np

# 1. Charger le fichier
df = pd.read_csv("data/PJME_hourly.csv", parse_dates=["Datetime"])

# 2. Ordre du temps + date comme index
df = df.sort_values("Datetime").set_index("Datetime")

# 3. Supprimer les heures en double
df = df[~df.index.duplicated(keep="first")]

# 4. Ajouter les heures manquantes et les remplir
df = df.asfreq("h")
print("Heures manquantes avant remplissage :", df["PJME_MW"].isna().sum())
df["PJME_MW"] = df["PJME_MW"].interpolate()
print("Taille du tableau :", df.shape)

# 5. Séparer dans le temps
train_end = pd.Timestamp("2015-12-31 23:00")
val_end = pd.Timestamp("2016-12-31 23:00")
train = df.loc[:train_end, "PJME_MW"]
print("Train : 2002 -> 2015 | Validation : 2016 | Test : 2017 -> 2018")

# 6. Mettre entre 0 et 1 (min et max calculés sur le TRAIN seulement)
vmin, vmax = train.min(), train.max()
scaled = (df["PJME_MW"] - vmin) / (vmax - vmin)
values = scaled.values
dates = scaled.index

# 7. Fabriquer les cartes
#    Devant : les 24 dernières heures
#    Derrière : les 24 heures suivantes (le lendemain)
#    Bonus : les 24 mêmes heures, mais il y a une semaine (pour une baseline)
INPUT = 24
HORIZON = 24
WEEK = 168

X, y, W = [], [], []
first_dates, last_dates = [], []
for t in range(WEEK, len(values) - HORIZON + 1):
    X.append(values[t - INPUT:t])
    y.append(values[t:t + HORIZON])
    W.append(values[t - WEEK:t - WEEK + HORIZON])
    first_dates.append(dates[t])
    last_dates.append(dates[t + HORIZON - 1])

X = np.array(X, dtype=np.float32)[..., np.newaxis]
y = np.array(y, dtype=np.float32)
W = np.array(W, dtype=np.float32)
first_dates = pd.DatetimeIndex(first_dates)
last_dates = pd.DatetimeIndex(last_dates)

# 8. Donner chaque carte à train / validation / test
#    (une carte dont le lendemain chevauche deux périodes est écartée)
train_mask = last_dates <= train_end
val_mask = (first_dates > train_end) & (last_dates <= val_end)
test_mask = first_dates > val_end

X_train, y_train, W_train = X[train_mask], y[train_mask], W[train_mask]
X_val, y_val, W_val = X[val_mask], y[val_mask], W[val_mask]
X_test, y_test, W_test = X[test_mask], y[test_mask], W[test_mask]
print("X_train", X_train.shape, "y_train", y_train.shape)
print("X_val  ", X_val.shape, "y_val  ", y_val.shape)
print("X_test ", X_test.shape, "y_test ", y_test.shape)

# 9. Sauvegarder pour les autres fichiers
np.savez("data/windows_24h.npz",
         X_train=X_train, y_train=y_train, W_train=W_train,
         X_val=X_val, y_val=y_val, W_val=W_val,
         X_test=X_test, y_test=y_test, W_test=W_test,
         vmin=vmin, vmax=vmax)
print("Fichier data/windows_24h.npz sauvegardé")