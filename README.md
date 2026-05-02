# Aircraft Fuel Monitoring System - ML

This repo trains a model to predict aircraft fuel consumption (kg).

## Setup

- Python 3.13
- Install dependencies:
  - `pandas`
  - `openpyxl`
  - `scikit-learn`
  - `joblib`

## Train

Run:

```
c:/btech/development/Aircraft-fuel-monitoring-system-/.venv/Scripts/python.exe c:/btech/development/Aircraft-fuel-monitoring-system-/train_model.py
```

This trains a `RandomForestRegressor` and saves `aircraft_fuel_model.pkl`.

## Test

Run:

```
c:/btech/development/Aircraft-fuel-monitoring-system-/.venv/Scripts/python.exe c:/btech/development/Aircraft-fuel-monitoring-system-/test_model.py
```

Accuracy is reported as R2 on the test split.

## Metrics

See `reports/metrics_report.txt` for the latest test metrics.
