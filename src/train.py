from pathlib import Path

import joblib
import pandas as pd
from sklearn.linear_model import Ridge

from src.data_loader import load_all_locations
from src.model import (
    HARMONIC_CONFIGS,
    create_harmonic_features,
    evaluate_harmonic_models,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_ROOT / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

ALPHA = 1.0


def train_final_models():
    data = load_all_locations()

    for location, (series, high_low) in data.items():
        df = series[["Date", "MSL"]].copy()
        df["Date"] = pd.to_datetime(df["Date"])
        df = df.sort_values("Date").reset_index(drop=True)

        results, _ = evaluate_harmonic_models(df)

        best = results.iloc[0]
        model_name = best["Model"]
        periods = HARMONIC_CONFIGS[model_name]

        reference_time = df["Date"].iloc[0]
        features = create_harmonic_features(
            df["Date"], periods, reference_time
        )

        model = Ridge(alpha=ALPHA)
        model.fit(features, df["MSL"].to_numpy())

        artifact = {
            "location": location,
            "model_name": model_name,
            "model": model,
            "periods": periods,
            "reference_time": reference_time,
            "trained_until": df["Date"].iloc[-1],
            "training_rows": len(df),
            "target": "MSL",
            "unit": "m",
            "frequency_minutes": 10,
            "alpha": ALPHA,
            "evaluation": {
                "method": "Chronological 80/20 split",
                "mae": float(best["MAE (m)"]),
                "rmse": float(best["RMSE (m)"]),
                "r2": float(best["R2"]),
            },
        }

        output_path = MODEL_DIR / f"tidecast_{location.lower()}_v1.joblib"
        joblib.dump(artifact, output_path)

        print(f"\n=== {location.upper()} ===")
        print(f"Model      : {model_name}")
        print(f"Data latih : {len(df):,} baris")
        print(f"RMSE uji   : {best['RMSE (m)']:.4f} m")
        print(f"Disimpan   : {output_path}")


if __name__ == "__main__":
    train_final_models()
