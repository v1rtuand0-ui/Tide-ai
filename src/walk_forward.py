from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import find_peaks
from scipy.optimize import linear_sum_assignment
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error

from src.data_loader import load_all_locations
from src.model import create_harmonic_features


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = PROJECT_ROOT / "reports"

ALPHA = 1.0
INITIAL_TRAIN_DAYS = 30
TEST_DAYS = 8
N_SPLITS = 4
FREQUENCY_MINUTES = 10
EVENT_TOLERANCE_MINUTES = 60
EVENT_PADDING_HOURS = 3

HARMONIC_CONFIGS = {
    "4 Komponen": [23.934, 12.421, 12.0, 25.819],
    "11 Komponen": [
        23.934, 12.421, 12.0, 25.819,
        12.658, 26.868, 6.210, 6.103, 8.177, 24.066, 11.967,
    ],
}


def detect_predicted_events(timestamps, predictions, test_start, test_end):
    events = []

    for kind, signal in (
        ("Pasang", predictions),
        ("Surut", -predictions),
    ):
        peaks, _ = find_peaks(signal, distance=30)

        for index in peaks:
            timestamp = timestamps[index]

            if test_start <= timestamp < test_end:
                height = predictions[index]
                events.append({
                    "Waktu": timestamp,
                    "Ketinggian (m)": float(height),
                    "Jenis": kind,
                })

    return pd.DataFrame(events)


def match_events(predicted, actual):
    tolerance = EVENT_TOLERANCE_MINUTES
    n_predicted = len(predicted)
    n_actual = len(actual)

    cost = np.full((n_predicted, n_actual), 1_000_000.0)

    for p_position, (_, p_event) in enumerate(predicted.iterrows()):
        for a_position, (_, a_event) in enumerate(actual.iterrows()):
            if p_event["Jenis"] != a_event["Jenis"]:
                continue

            time_error = abs(
                (p_event["Waktu"] - a_event["Waktu"]).total_seconds()
            ) / 60

            if time_error <= tolerance:
                cost[p_position, a_position] = time_error

    row_indices, column_indices = linear_sum_assignment(cost)

    timing_errors = []
    height_errors = []

    for p_index, a_index in zip(row_indices, column_indices):
        if cost[p_index, a_index] > tolerance:
            continue

        p_event = predicted.iloc[p_index]
        a_event = actual.iloc[a_index]

        timing_errors.append(float(cost[p_index, a_index]))
        height_errors.append(abs(
            p_event["Ketinggian (m)"] - a_event["Ketinggian (m)"]
        ))

    matched = len(timing_errors)

    precision = matched / n_predicted if n_predicted else np.nan
    recall = matched / n_actual if n_actual else np.nan

    return {
        "Jumlah Prediksi HL": n_predicted,
        "Jumlah HL Aktual": n_actual,
        "HL Cocok": matched,
        "Precision HL": precision,
        "Recall HL": recall,
        "MAE Waktu HL (menit)": (
            float(np.mean(timing_errors)) if timing_errors else np.nan
        ),
        "MAE Tinggi HL (m)": (
            float(np.mean(height_errors)) if height_errors else np.nan
        ),
    }

def evaluate_fold(series, high_low, location, model_name, periods, fold):
    first_time = series["Date"].iloc[0]
    test_start = first_time + pd.Timedelta(
        days=INITIAL_TRAIN_DAYS + fold * TEST_DAYS
    )
    test_end = test_start + pd.Timedelta(days=TEST_DAYS)

    train = series[series["Date"] < test_start].copy()
    test = series[
        (series["Date"] >= test_start)
        & (series["Date"] < test_end)
    ].copy()

    if train.empty or test.empty:
        raise ValueError(
            f"Data train/test kosong: {location}, fold {fold + 1}"
        )

    reference_time = train["Date"].iloc[0]

    X_train = create_harmonic_features(
        train["Date"], periods, reference_time
    )
    X_test = create_harmonic_features(
        test["Date"], periods, reference_time
    )

    model = Ridge(alpha=ALPHA)
    model.fit(X_train, train["MSL"].to_numpy())

    actual_values = test["MSL"].to_numpy()
    predictions = model.predict(X_test)

    mae = mean_absolute_error(actual_values, predictions)
    rmse = np.sqrt(mean_squared_error(actual_values, predictions))

    padding = pd.Timedelta(hours=EVENT_PADDING_HOURS)
    prediction_times = pd.date_range(
        test_start - padding,
        test_end + padding,
        freq=f"{FREQUENCY_MINUTES}min",
        inclusive="left",
    )

    prediction_features = create_harmonic_features(
        pd.Series(prediction_times),
        periods,
        reference_time,
    )
    extended_predictions = model.predict(prediction_features)

    predicted_events = detect_predicted_events(
        prediction_times,
        extended_predictions,
        test_start,
        test_end,
    )

    actual_events = high_low[
        (high_low["Waktu"] >= test_start)
        & (high_low["Waktu"] < test_end)
    ].copy()

    event_metrics = match_events(
        predicted_events.reset_index(drop=True),
        actual_events.reset_index(drop=True),
    )

    return {
        "Lokasi": location,
        "Model": model_name,
        "Fold": fold + 1,
        "Awal Uji": test_start,
        "Akhir Uji": test_end,
        "Baris Train": len(train),
        "Baris Test": len(test),
        "MAE (m)": float(mae),
        "RMSE (m)": float(rmse),
        **event_metrics,
    }


def run_walk_forward():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    all_data = load_all_locations()
    results = []

    for location, (series, high_low) in all_data.items():
        series = series.sort_values("Date").reset_index(drop=True)
        high_low = high_low.sort_values("Waktu").reset_index(drop=True)

        print(f"\n=== {location} ===")

        for model_name, periods in HARMONIC_CONFIGS.items():
            for fold in range(N_SPLITS):
                result = evaluate_fold(
                    series,
                    high_low,
                    location,
                    model_name,
                    periods,
                    fold,
                )
                results.append(result)

                print(
                    f"{model_name} | Fold {fold + 1} | "
                    f"RMSE={result['RMSE (m)']:.4f} m | "
                    f"MAE={result['MAE (m)']:.4f} m"
                )

    folds_df = pd.DataFrame(results)

    summary_df = (
        folds_df.groupby(["Lokasi", "Model"])
        .agg(
            **{
                "RMSE Rata-rata (m)": ("RMSE (m)", "mean"),
                "RMSE Std (m)": ("RMSE (m)", "std"),
                "MAE Rata-rata (m)": ("MAE (m)", "mean"),
                "MAE Waktu HL (menit)": (
                    "MAE Waktu HL (menit)", "mean"
                ),
                "MAE Tinggi HL (m)": (
                    "MAE Tinggi HL (m)", "mean"
                ),
                "Precision HL": ("Precision HL", "mean"),
                "Recall HL": ("Recall HL", "mean"),
                "Total HL Cocok": ("HL Cocok", "sum"),
            }
        )
        .reset_index()
    )

    folds_path = REPORT_DIR / "walk_forward_folds.csv"
    summary_path = REPORT_DIR / "walk_forward_summary.csv"

    folds_df.to_csv(folds_path, index=False)
    summary_df.to_csv(summary_path, index=False)

    print("\n=== RINGKASAN WALK-FORWARD ===")
    print(summary_df.to_string(index=False))
    print(f"\nLaporan fold: {folds_path}")
    print(f"Ringkasan: {summary_path}")


if __name__ == "__main__":
    run_walk_forward()

