from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.data_loader import load_all_locations
from src.compare import build_candidates, fit_predict_candidate


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = PROJECT_ROOT / "reports" / "comparison"


def calculate_split_metrics(actual, predicted):
    return {
        "MAE (m)": float(mean_absolute_error(actual, predicted)),
        "RMSE (m)": float(np.sqrt(mean_squared_error(actual, predicted))),
        "R2": float(r2_score(actual, predicted)),
    }


def evaluate_location(location, series):
    series = series.copy()
    series["Date"] = pd.to_datetime(series["Date"])
    series = (
        series.sort_values("Date")
        .dropna(subset=["Date", "MSL"])
        .reset_index(drop=True)
    )

    total = len(series)
    train_end = int(total * 0.70)
    validation_end = int(total * 0.85)

    train = series.iloc[:train_end].copy()
    validation = series.iloc[train_end:validation_end].copy()

    y_train = train["MSL"].to_numpy()
    y_validation = validation["MSL"].to_numpy()

    validation_results = []

    for candidate in build_candidates():
        try:
            predictions = fit_predict_candidate(
                candidate, train, y_train, validation["Date"]
            )
            rmse = float(
                np.sqrt(mean_squared_error(y_validation, predictions))
            )

            family = (
                candidate[0].split(" | alpha=")[0]
                if candidate[1] == "harmonic"
                else candidate[0]
            )

            validation_results.append({
                "Candidate": candidate,
                "Model": candidate[0],
                "Family": family,
                "Validation RMSE": rmse,
            })
        except Exception as error:
            print(f"PERINGATAN: {location} - {candidate[0]} gagal: {error}")

    if not validation_results:
        raise RuntimeError(f"Tidak ada kandidat berhasil untuk {location}")

    family_best = {}
    for item in sorted(
        validation_results,
        key=lambda x: x["Validation RMSE"],
    ):
        family_best.setdefault(item["Family"], item)

    rows = []

    for family, item in family_best.items():
        candidate = item["Candidate"]

        train_predictions = fit_predict_candidate(
            candidate, train, y_train, train["Date"]
        )
        validation_predictions = fit_predict_candidate(
            candidate, train, y_train, validation["Date"]
        )

        for split_name, actual, predicted in [
            ("Train", y_train, train_predictions),
            ("Validation", y_validation, validation_predictions),
        ]:
            metrics = calculate_split_metrics(actual, predicted)
            rows.append({
                "Lokasi": location,
                "Kelompok Model": family,
                "Model": item["Model"],
                "Split": split_name,
                **metrics,
            })

    return rows


def main():
    test_path = REPORT_DIR / "test_metrics.csv"

    if not test_path.exists():
        raise FileNotFoundError(
            "test_metrics.csv tidak ditemukan. Hentikan evaluasi."
        )

    test_df = pd.read_csv(test_path)
    required = {
        "Lokasi", "Kelompok Model", "Model",
        "MAE (m)", "RMSE (m)", "R2",
    }
    if not required.issubset(test_df.columns):
        raise ValueError("Kolom test_metrics.csv tidak sesuai.")

    rows = []
    all_data = load_all_locations()

    for location, data in all_data.items():
        rows.extend(evaluate_location(location, data[0]))

    train_validation_df = pd.DataFrame(rows)

    test_split_df = test_df[
        ["Lokasi", "Kelompok Model", "Model", "MAE (m)", "RMSE (m)", "R2"]
    ].copy()
    test_split_df["Split"] = "Test"

    result = pd.concat(
        [train_validation_df, test_split_df],
        ignore_index=True,
    )

    result["Split"] = pd.Categorical(
        result["Split"],
        categories=["Train", "Validation", "Test"],
        ordered=True,
    )
    result = result.sort_values(
        ["Lokasi", "Kelompok Model", "Split"]
    ).reset_index(drop=True)

    output_path = REPORT_DIR / "split_metrics.csv"
    result.to_csv(output_path, index=False, encoding="utf-8-sig")

    print("\n=== EVALUASI TRAIN - VALIDATION - TEST ===")
    print(result.to_string(index=False))
    print(f"\nLaporan tersimpan: {output_path}")
    print("Catatan: metrik Test diambil dari test_metrics.csv yang sudah ada.")


if __name__ == "__main__":
    main()
