# Aircraft Fuel Monitoring System - ML

This repo trains a model to predict aircraft fuel consumption (kg) from flight and aircraft features.

## Project Overview

The goal is to estimate fuel consumed per flight using structured flight data. The project uses a
scikit-learn pipeline with preprocessing for categorical data and a random forest regressor.

Key points:

- Task type: regression
- Target: `Fuel_Consumed_kg`
- Evaluation metric: R2 (reported as accuracy %)
- Model: `RandomForestRegressor` with one-hot encoding for `Aircraft_Type`

## Setup

- Python 3.13
- Install dependencies:
  - `pandas`
  - `openpyxl`
  - `scikit-learn`
  - `joblib`

## Data

Files:

- `aircraft_fuel_ml_dataset_900_rows (1) cl.xlsx` (full dataset, 900 rows)
- `train_data.xlsx` (train split, 630 rows)
- `test_data.xlsx` (test split, 270 rows)

Columns:

- `Flight_ID`
- `Aircraft_Type` (categorical)
- `Distance_km`
- `Cruise_Altitude_ft`
- `Cruise_Speed_kmh`
- `Payload_kg`
- `Wind_Speed_kmh`
- `Outside_Temperature_C`
- `Fuel_Consumed_kg` (target)
- `Fuel_Efficiency_kg_per_km`

Model features used:

- `Aircraft_Type`
- `Distance_km`
- `Cruise_Altitude_ft`
- `Cruise_Speed_kmh`
- `Payload_kg`
- `Wind_Speed_kmh`
- `Outside_Temperature_C`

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

Latest test result:

- R2: 0.8811 (88.11%)

## Model Details

Pipeline:

- Categorical: one-hot encode `Aircraft_Type`
- Numeric: pass-through
- Estimator: `RandomForestRegressor` (`n_estimators=300`, `random_state=42`, `n_jobs=-1`)

## Project Structure

- `train_model.py`: trains and saves the model
- `test_model.py`: evaluates the saved model on the test split
- `aircraft_fuel_model.pkl`: trained model artifact
- `reports/metrics_report.txt`: latest metrics report
