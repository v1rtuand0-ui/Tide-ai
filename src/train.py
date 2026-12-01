from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.compare import ALL_HARMONIC_CONFIGS, ALPHA_CANDIDATES
from src.data_loader import load_all_locations
from src.model import create_harmonic_features

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_ROOT / "models"


def train_final_models():
    data = load_all_locations()
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    for location, (series, _) in data.items():
        df = series[["Date", "MSL"]].copy()
        df["Date"] = pd.to_datetime(df["Date"])
        df = (
            df.sort_values("Date")
            .dropna(subset=["Date", "MSL"])
            .reset_index(drop=True)
        )

        total = len(df)
        train_end = int(total * 0.70)
        validation_end = int(total * 0.85)

        train = df.iloc[:train_end].copy()
        validation = df.iloc[train_end:validation_end].copy()
        test = df.iloc[validation_end:].copy()

        if min(len(train), len(validation), len(test)) == 0:
            raise ValueError(f"Data {location} tidak cukup untuk split 70/15/15.")

        reference_time = train["Date"].iloc[0]
        y_train = train["MSL"].to_numpy()
        y_validation = validation["MSL"].to_numpy()

        candidates = []

        # Pemilihan konfigurasi dan alpha hanya menggunakan validation.
        for model_name, periods in ALL_HARMONIC_CONFIGS.items():
            X_train = create_harmonic_features(
                train["Date"], periods, reference_time
            )
            X_validation = create_harmonic_features(
                validation["Date"], periods, reference_time
            )

            for alpha in ALPHA_CANDIDATES:
                model = Ridge(alpha=alpha)
                model.fit(X_train, y_train)
                predictions = model.predict(X_validation)

                rmse = float(
                    np.sqrt(mean_squared_error(y_validation, predictions))
                )

                candidates.append({
                    "model_name": model_name,
                    "periods": periods,
                    "alpha": float(alpha),
                    "validation_rmse": rmse,
                })

        best = min(candidates, key=lambda item: item["validation_rmse"])

        # Fit final menggunakan gabungan train dan validation.
        train_validation = pd.concat(
            [train, validation], ignore_index=True
        )
        y_train_validation = train_validation["MSL"].to_numpy()

        reference_time = train_validation["Date"].iloc[0]
        X_train_validation = create_harmonic_features(
            train_validation["Date"],
            best["periods"],
            reference_time,
        )
        X_test = create_harmonic_features(
            test["Date"],
            best["periods"],
            reference_time,
        )

        final_model = Ridge(alpha=best["alpha"])
        final_model.fit(X_train_validation, y_train_validation)

        test_predictions = final_model.predict(X_test)
        y_test = test["MSL"].to_numpy()

        mae = float(mean_absolute_error(y_test, test_predictions))
        rmse = float(np.sqrt(mean_squared_error(y_test, test_predictions)))
        r2 = float(r2_score(y_test, test_predictions))

        training_range = float(
            train_validation["MSL"].max() - train_validation["MSL"].min()
        )
        nrmse = (
            float(rmse / training_range * 100)
            if training_range > 0 else float("nan")
        )

        # Model produksi: fit ulang menggunakan seluruh data setelah evaluasi.
        X_full = create_harmonic_features(
            df["Date"], best["periods"], reference_time
        )
        production_model = Ridge(alpha=best["alpha"])
        production_model.fit(X_full, df["MSL"].to_numpy())
        artifact = {
            "location": location,
            "model_name": best["model_name"],
            "model": production_model,
            "periods": best["periods"],
            "reference_time": reference_time,
            "trained_from": df["Date"].iloc[0],
            "trained_until": df["Date"].iloc[-1],
            "training_rows": len(df),
            "target": "MSL",
            "unit": "m",
            "frequency_minutes": 10,
            "alpha": best["alpha"],
            "evaluation": {
                "method": (
                    "Chronological 70/15/15 split; "
                    "selection on validation; final fit on train+validation"
                ),
                "train_rows": len(train),
                "validation_rows": len(validation),
                "test_rows": len(test),
                "validation_rmse": best["validation_rmse"],
                "fit_end": train_validation["Date"].iloc[-1],
                "test_start": test["Date"].iloc[0],
                "test_end": test["Date"].iloc[-1],
                "mae": mae,
                "rmse": rmse,
                "r2": r2,
                "nrmse": nrmse,
            },
        }

        output_path = MODEL_DIR / f"tidecast_{location.lower()}_v1.joblib"
        joblib.dump(artifact, output_path)

        print(f"\n=== {location.upper()} ===")
        print(f"Model             : {best['model_name']}")
        print(f"Komponen          : {len(best['periods'])}")
        print(f"Alpha             : {best['alpha']}")
        print(f"Train             : {len(train):,} baris")
        print(f"Validation        : {len(validation):,} baris")
        print(f"Train + validation: {len(train_validation):,} baris")
        print(f"Test              : {len(test):,} baris")
        print(f"Validation RMSE   : {best['validation_rmse']:.5f} m")
        print(f"Test MAE          : {mae:.5f} m")
        print(f"Test RMSE         : {rmse:.5f} m")
        print(f"Test R2           : {r2:.5f}")
        print(f"Test NRMSE        : {nrmse:.3f}%")
        print(f"Disimpan          : {output_path}")


if __name__ == "__main__":
    train_final_models()
