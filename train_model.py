from pathlib import Path

import pandas as pd
from joblib import dump
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestRegressor

BASE = Path(r"c:\btech\development\Aircraft-fuel-monitoring-system-")
TRAIN_PATH = BASE / "train_data.xlsx"
MODEL_PATH = BASE / "aircraft_fuel_model.pkl"

TARGET = "Fuel_Consumed_kg"
FEATURE_COLS = [
    "Aircraft_Type",
    "Distance_km",
    "Cruise_Altitude_ft",
    "Cruise_Speed_kmh",
    "Payload_kg",
    "Wind_Speed_kmh",
    "Outside_Temperature_C",
]

train_df = pd.read_excel(TRAIN_PATH)

categorical_cols = ["Aircraft_Type"]
numeric_cols = [c for c in FEATURE_COLS if c not in categorical_cols]

preprocess = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
        ("num", "passthrough", numeric_cols),
    ]
)

model = RandomForestRegressor(
    n_estimators=300,
    random_state=42,
    n_jobs=-1,
)

pipeline = Pipeline(
    steps=[
        ("preprocess", preprocess),
        ("model", model),
    ]
)

X_train = train_df[FEATURE_COLS]
y_train = train_df[TARGET]

pipeline.fit(X_train, y_train)

dump(pipeline, MODEL_PATH)
print(f"Saved model to {MODEL_PATH}")
