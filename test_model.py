from pathlib import Path

import pandas as pd
from joblib import load
from sklearn.metrics import r2_score

BASE = Path(r"c:\btech\development\Aircraft-fuel-monitoring-system-")
TEST_PATH = BASE / "test_data.xlsx"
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

model = load(MODEL_PATH)

test_df = pd.read_excel(TEST_PATH)
X_test = test_df[FEATURE_COLS]
y_test = test_df[TARGET]

preds = model.predict(X_test)

r2 = r2_score(y_test, preds)
accuracy_percent = r2 * 100

print(f"R2: {r2:.4f}")
print(f"Accuracy (%): {accuracy_percent:.2f}")
