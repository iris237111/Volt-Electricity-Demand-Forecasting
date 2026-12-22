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

# 6. Mettre la consommation entre 0 et 1 (min et max calculés sur le TRAIN seulement)
vmin, vmax = train.min(), train.max()
values = ((df["PJME_MW"] - vmin) / (vmax - vmin)).values.astype("float32")
dates = df.index

# 7. Le calendrier de CHAQUE heure, écrit avec des sinus et cosinus.
#    Pourquoi ? 23 h et 0 h sont voisines, décembre et janvier aussi.
#    Un cercle (sin, cos) respecte cette proximité, un simple nombre non.
hour = dates.hour.values
dow = dates.dayofweek.values          # 0 = lundi, 6 = dimanche
month = dates.month.values
cal = np.column_stack([
    np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24),
    np.sin(2 * np.pi * dow / 7), np.cos(2 * np.pi * dow / 7),
    np.sin(2 * np.pi * (month - 1) / 12), np.cos(2 * np.pi * (month - 1) / 12),
    (dow >= 5).astype(float),         # 1 si week-end
]).astype("float32")
print("Calendrier :", cal.shape, "(7 colonnes par heure)")

# 8. Les "cartes" : chaque carte est repérée par t = la première heure à prédire.
#    Devant : les 24 heures avant t (+ leur calendrier), la même journée il y a 7 jours,
#             et le calendrier des 24 heures à prédire.
#    Derrière : les 24 heures à partir de t.
INPUT, HORIZON, WEEK = 24, 24, 168
t_all = np.arange(WEEK, len(values) - HORIZON + 1)
first = dates[t_all]
last = dates[t_all + HORIZON - 1]

train_t = t_all[last <= train_end]
val_t = t_all[(first > train_end) & (last <= val_end)]
test_t = t_all[first > val_end]
print("Cartes train :", len(train_t), "| validation :", len(val_t), "| test :", len(test_t))

# 9. Sauvegarder
np.savez("data/series_v2.npz",
         values=values, cal=cal,
         train_t=train_t, val_t=val_t, test_t=test_t,
         vmin=vmin, vmax=vmax)
print("Fichier data/series_v2.npz sauvegardé")