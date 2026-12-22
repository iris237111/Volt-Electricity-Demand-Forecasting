# Application de prévision électrique

Application locale pour le projet « Prévision de la consommation électrique à court terme par Deep Learning ».

L'application propose deux modes :

- **Prévision live** : récupère sans clé les mesures « Instantaneous » exposées par le Data Viewer public de PJM, les transforme en série horaire et lance le checkpoint LSTM v3, GRU v3 ou CNN v3 pour prévoir les prochaines 24 heures. L'interface actualise la prévision toutes les cinq minutes.
- **Évaluation historique** : affiche les prévisions pré-calculées sur les dates du jeu de test PJME, avec consommation réelle et métriques MAE, RMSE et MAPE.

Le mode live s'appuie sur le [Data Viewer public de PJM](https://dataviewer.pjm.com/dataviewer/pages/public/load.jsf), qui publie des mesures actualisées toutes les cinq minutes. Son graphique expose au plus 72 heures de mesures récentes. Cette application utilise son point de données public non documenté, qui peut évoluer indépendamment de l'application. Ce mode n'utilise pas l'API Data Miner authentifiée.

La zone live par défaut est `Mid-Atlantic Region` (modifiable par `PJM_LOAD_AREA` dans `.env`). Les modèles restent entraînés sur le jeu historique `PJME`. Comme le Data Viewer ne livre que 72 h, le vecteur hebdomadaire normalement fourni au modèle est approché par la même période de la journée trois jours plus tôt. Cette prévision live permet une démonstration avec des mesures récentes, mais cette approximation et la correspondance des périmètres doivent être prises en compte dans l'interprétation scientifique. Le graphique live n'affiche pas de consommation réelle future ni de métriques de validation.

## Lancer l'API Flask

Depuis la racine du projet, dans un terminal :

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r backend\requirements.txt
python backend\app.py
```

Le mode live est activé sans compte PJM ni clé API. Pour choisir une autre zone, règle éventuellement :

```env
PJM_LOAD_AREA=Mid-Atlantic Region
```

Redémarre Flask après avoir modifié `.env`. Si le Data Viewer public est momentanément indisponible, utilise le mode d'évaluation historique.

## Lancer l'interface React

Dans un deuxième terminal, depuis la racine du projet :

```powershell
cd frontend
npm install
npm run dev
```

Ouvre ensuite l'adresse indiquée par Vite (par défaut `http://127.0.0.1:5173`). Le proxy Vite transmet automatiquement `/api` à Flask sur le port 5000.

Les artefacts requis sont `data/PJME_hourly.csv`, `data/series_v2.npz`, les checkpoints `data/{lstm,gru,cnn}_v3_best.pt`, et les sorties `data/pred_*_v3.npz`. PyTorch est inclus dans les dépendances backend pour recharger les modèles en mode live.
