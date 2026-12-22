# Volt | 24-hour electricity demand forecasting

Volt compares LSTM, GRU and 1D CNN forecasts for hourly electricity demand. The React dashboard and Flask API support historical evaluation on PJME data and a live demonstration using recent PJM measurements.

![GRU forecasts over 24 hours](figures/gru_v3_exemples.png)

## Run locally

From the project root, start the API in a Python virtual environment.

~~~sh
python -m pip install -r backend/requirements.txt
python backend/app.py
~~~

In a second terminal, start the dashboard and open the address printed by Vite.

~~~sh
cd frontend
npm ci
npm run dev
~~~

The saved models and predictions are included. Historical evaluation compares forecasts with observed demand using MAE, RMSE and MAPE. The live demo depends on a public PJM endpoint and approximates weekly history using data from three days earlier. Use the historical test set for model comparisons.

## Explore the project

- [Application guide in French](README_APPLICATION.md) covers configuration and live data limitations.
- [Exploratory analysis](EDA.ipynb) and [results](Resultats.ipynb) document the experiments.
- [Model training](3c_modele_v3.py) uses the series prepared by [1b_preparation_v2.py](1b_preparation_v2.py).
- Run [1_preparation.py](1_preparation.py) to generate data/windows_24h.npz for the baseline and original LSTM experiments. Training and notebook dependencies are separate from the API requirements.
- [Project guide](output/pdf/Guide_complet_projet_Volt.pdf) and [poster](output/pdf/Volt_Poster_Prevision_Electrique.pdf)
