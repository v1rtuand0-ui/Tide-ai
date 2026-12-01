from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.data_loader import load_all_locations
from src.model import create_harmonic_features


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "reports" / "horizon_backtest"

INTERVAL_MINUTES = 10
TRAIN_DAYS = 30
ALPHA = 1.0
STEPS_PER_DAY = 24 * 60 // INTERVAL_MINUTES

HORIZONS = {
    "1 hari": 1,
    "3 hari": 3,
    "7 hari": 7,
    "30 hari": 30,
}

CONFIGS = {
    "4 Komponen": [23.934, 12.421, 12.0, 25.819],
    "11 Komponen": [
        23.934, 12.421, 12.0, 25.819,
        6.210, 6.103, 8.177, 24.066,
        11.967, 26.868, 12.658,
    ],
}


def metrics(actual, predicted):
    return {
        "MAE (m)": mean_absolute_error(actual, predicted),
        "RMSE (m)": np.sqrt(mean_squared_error(actual, predicted)),
        "R2": r2_score(actual, predicted),
    }


def evaluate_location(location, series):
    df = series[["Date", "MSL"]].copy()
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date").reset_index(drop=True)

    if df[["Date", "MSL"]].isna().any().any():
        raise ValueError(f"{location}: terdapat Date/MSL kosong.")

    if df["Date"].duplicated().any():
        raise ValueError(f"{location}: terdapat timestamp duplikat.")

    intervals = df["Date"].diff().dropna()
    expected = pd.Timedelta(minutes=INTERVAL_MINUTES)

    if not (intervals == expected).all():
        raise ValueError(
            f"{location}: interval data tidak konsisten "
            f"setiap {INTERVAL_MINUTES} menit."
        )

    minimum_train = TRAIN_DAYS * STEPS_PER_DAY
    rows = []

    for horizon_name, horizon_days in HORIZONS.items():
        horizon_steps = horizon_days * STEPS_PER_DAY
        last_origin = len(df) - horizon_steps

        if last_origin < minimum_train:
            print(f"{location} | {horizon_name}: data tidak cukup.")
            continue

        # Setiap fold menggunakan periode test yang tidak tumpang tindih.
        origins = range(
            minimum_train,
            last_origin + 1,
            horizon_steps,
        )

        fold_count = 0

        for origin in origins:
            train = df.iloc[:origin]
            test = df.iloc[origin:origin + horizon_steps]

            if len(test) != horizon_steps:
                continue

            reference_time = train["Date"].iloc[0]
            y_train = train["MSL"].to_numpy()
            y_test = test["MSL"].to_numpy()

            for model_name, periods in CONFIGS.items():
                X_train = create_harmonic_features(
                    train["Date"], periods, reference_time
                )
                X_test = create_harmonic_features(
                    test["Date"], periods, reference_time
                )

                model = Ridge(alpha=ALPHA)
                model.fit(X_train, y_train)
                prediction = model.predict(X_test)

                rows.append({
                    "Lokasi": location,
                    "Model": model_name,
                    "Horizon": horizon_name,
                    "Fold": fold_count + 1,
                    "Alpha": ALPHA,
                    "Jumlah Training": len(train),
                    "Jumlah Testing": len(test),
                    "Mulai Testing": test["Date"].iloc[0],
                    "Akhir Testing": test["Date"].iloc[-1],
                    **metrics(y_test, prediction),
                })

            fold_count += 1

        print(
            f"{location} | {horizon_name}: "
            f"{fold_count} fold selesai."
        )

    return rows


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    all_data = load_all_locations()
    rows = []

    for location, (series, _) in all_data.items():
        print(f"\n=== {location.upper()} ===")
        rows.extend(evaluate_location(location, series))

    if not rows:
        raise RuntimeError("Tidak ada hasil backtesting.")

    folds = pd.DataFrame(rows)
    folds.to_csv(
        OUTPUT_DIR / "horizon_backtest_folds.csv",
        index=False,
        encoding="utf-8-sig",
    )

    summary = (
        folds.groupby(
            ["Lokasi", "Model", "Horizon"], as_index=False
        )
        .agg(
            Jumlah_Fold=("Fold", "count"),
            MAE_Rata_Rata=("MAE (m)", "mean"),
            RMSE_Rata_Rata=("RMSE (m)", "mean"),
            RMSE_Std=("RMSE (m)", "std"),
            R2_Rata_Rata=("R2", "mean"),
        )
    )

    summary.to_csv(
        OUTPUT_DIR / "horizon_backtest_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print("\n=== RINGKASAN HASIL ===")
    print(summary.to_string(index=False))
    print(f"\nLaporan tersimpan di: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
