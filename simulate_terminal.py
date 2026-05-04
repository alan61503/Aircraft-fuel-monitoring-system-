import argparse
import random
import time
from pathlib import Path

import pandas as pd
from joblib import load

BASE = Path(r"c:\btech\development\Aircraft-fuel-monitoring-system-")
MODEL_PATH = BASE / "aircraft_fuel_model.pkl"
DEFAULT_LOG_PATH = BASE / "reports" / "sim_output.txt"

FEATURE_COLS = [
    "Aircraft_Type",
    "Distance_km",
    "Cruise_Altitude_ft",
    "Cruise_Speed_kmh",
    "Payload_kg",
    "Wind_Speed_kmh",
    "Outside_Temperature_C",
]

AIRCRAFT_TYPES = [
    "A320",
    "A330",
    "B737",
    "B777",
    "B787",
]


def build_step_features():
    return {
        "Aircraft_Type": random.choice(AIRCRAFT_TYPES),
        "Distance_km": random.randint(50, 140),
        "Cruise_Altitude_ft": random.randint(28000, 38000),
        "Cruise_Speed_kmh": random.randint(740, 900),
        "Payload_kg": random.randint(8000, 24000),
        "Wind_Speed_kmh": random.randint(-40, 80),
        "Outside_Temperature_C": random.randint(-60, -35),
    }


def format_gauge(level, capacity, width=28):
    ratio = max(0.0, min(1.0, level / capacity))
    filled = int(ratio * width)
    bar = "#" * filled + "-" * (width - filled)
    return f"[{bar}] {ratio * 100:5.1f}%"


def main():
    parser = argparse.ArgumentParser(description="Terminal fuel simulation")
    parser.add_argument("--duration", type=int, default=30, help="Run time in seconds")
    parser.add_argument("--interval", type=float, default=1.0, help="Seconds per step")
    parser.add_argument("--log", type=str, default=str(DEFAULT_LOG_PATH))
    parser.add_argument("--use-model", action="store_true")
    parser.add_argument("--no-model", dest="use_model", action="store_false")
    parser.set_defaults(use_model=True)
    args = parser.parse_args()

    model = None
    if args.use_model and MODEL_PATH.exists():
        model = load(MODEL_PATH)

    steps = max(1, int(args.duration / args.interval))
    capacity_kg = 120000.0
    fuel_kg = 80000.0

    log_path = Path(args.log)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    leak_step = random.randint(int(steps * 0.4), int(steps * 0.7))
    leak_active = False

    with log_path.open("w", encoding="utf-8") as log_file:
        header = "step,time_s,fuel_kg,burn_kg,wind_kmh,temp_c,alert\n"
        log_file.write(header)

        print("Starting terminal fuel simulation...")
        print(f"Model used: {bool(model)}")
        print(f"Log file: {log_path}")
        print("-")

        for step in range(1, steps + 1):
            t_sec = int(step * args.interval)
            features = build_step_features()

            if model:
                row = pd.DataFrame([features], columns=FEATURE_COLS)
                predicted = float(model.predict(row)[0])
                burn_kg = predicted * 0.005
            else:
                burn_kg = 320 + (features["Distance_km"] * 3.2)

            if step == leak_step:
                leak_active = True
            if leak_active:
                burn_kg *= 1.25

            burn_kg = max(120.0, burn_kg)
            fuel_kg = max(0.0, fuel_kg - burn_kg)

            alert = ""
            if leak_active and step == leak_step:
                alert = "LEAK DETECTED"
            elif fuel_kg <= capacity_kg * 0.1:
                alert = "CRITICAL LOW"
            elif fuel_kg <= capacity_kg * 0.25:
                alert = "LOW FUEL"

            gauge = format_gauge(fuel_kg, capacity_kg)
            line = (
                f"T+{t_sec:02d}s | Fuel {fuel_kg:8.1f} kg | Burn {burn_kg:6.1f} kg | "
                f"Wind {features['Wind_Speed_kmh']:>4} km/h | Temp {features['Outside_Temperature_C']:>3} C | "
                f"{gauge}"
            )
            if alert:
                line += f" | ALERT: {alert}"

            print(line)
            log_file.write(
                f"{step},{t_sec},{fuel_kg:.1f},{burn_kg:.1f},{features['Wind_Speed_kmh']},"
                f"{features['Outside_Temperature_C']},{alert}\n"
            )

            if fuel_kg <= 0:
                print("Fuel exhausted. Simulation ending.")
                break

            time.sleep(args.interval)


if __name__ == "__main__":
    main()
