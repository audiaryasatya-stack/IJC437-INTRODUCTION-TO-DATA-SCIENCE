# IJC437 – Smart Building Energy: Rhythms, Day Types and Predictability

Analysis of a full year of 5-minute IoT data from the GECAD smart research building in Porto
(Gomes, Pinto & Vale, 2022; [Zenodo 6778782](https://doi.org/10.5281/zenodo.6778782)).
The project asks when and where energy is consumed, whether day types can be discovered without calendar labels,
and how accurately hourly consumption can be predicted one day ahead.

## Key findings
- A strong weekly rhythm (autocorrelation peaks at 7/14/21 days) even though the data contain no dates; weekends use ≈ 24 % less energy.
- A ≈ 2.9 kW base load from sockets and the server room (Zone 2 = 46 % of power); PV covers only ≈ 19 % of demand.
- K-means on daily shape profiles (K = 2, silhouette 0.54) recovers all 10 Portuguese public holidays of 2019 that fell on a weekday.
- Random Forest forecasts hourly load with MAPE ≈ 6 % in stable conditions, but fails after a metering change on day 295 (MAPE ≈ 36 %), while Ridge and the naive baseline hold up – a real case of concept drift.

## Repository structure
```
code/smart_building_data.py   # data loading + cleaning
code/module3_analysis.py      # EDA, clustering, forecasting (RQ1–RQ3)
figures/module3/              # generated figures
results/module3/              # results.json and CSV tables
data/                         # put dataset.xlsx here (not included)
```

## How to run
```bash
pip install -r requirements.txt
# download dataset.xlsx from https://doi.org/10.5281/zenodo.6778782 into data/
python code/module3_analysis.py
```
All figures and `results/module3/results.json` are produced in about two minutes (random seed 42).

## Video walkthrough
https://drive.google.com/drive/folders/197hxC2XkIDLu3cYWETnQLCciWsjCBrUc?usp=sharing
