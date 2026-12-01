from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.data_loader import load_all_locations
from src.model import create_harmonic_features, HARMONIC_CONFIGS


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = PROJECT_ROOT / "reports" / "comparison"

ALPHA_CANDIDATES = [0.01, 0.1, 1.0, 10.0, 100.0]

EXTRA_HARMONIC_CONFIGS = {
    "11 Komponen": [
        23.934, 12.421, 12.0, 25.819,
        12.658, 26.868, 6.210, 6.103,
        8.177, 24.066, 11.967,
    ]
}

ALL_HARMONIC_CONFIGS = {
    **HARMONIC_CONFIGS,
    **EXTRA_HARMONIC_CONFIGS,
}


def elapsed_hours(dates, reference_time):
    dates = pd.to_datetime(dates)
    return (
        (dates - reference_time).dt.total_seconds().to_numpy() / 3600.0
    ).reshape(-1, 1)


def build_candidates():
    candidates = [
        ("Dummy Regressor", "dummy", None, None),
        ("Linear Regression", "linear", None, None),
        ("Polynomial Regression D2", "polynomial", 2, None),
        ("Polynomial Regression D3", "polynomial", 3, None),
    ]

    for config_name, periods in ALL_HARMONIC_CONFIGS.items():
        for alpha in ALPHA_CANDIDATES:
            candidates.append(
                (f"{config_name} | alpha={alpha}", "harmonic", periods, alpha)
            )

    return candidates


def fit_predict_candidate(candidate, train, target_train, predict_dates):
    name, model_type, parameter, alpha = candidate
    reference_time = train["Date"].iloc[0]

    if model_type == "harmonic":
        X_train = create_harmonic_features(
            train["Date"], parameter, reference_time
        )
        X_predict = create_harmonic_features(
            pd.Series(pd.to_datetime(predict_dates)),
            parameter,
            reference_time,
        )
        model = Ridge(alpha=alpha)

    else:
        X_train = elapsed_hours(train["Date"], reference_time)
        X_predict = elapsed_hours(predict_dates, reference_time)

        if model_type == "dummy":
            model = DummyRegressor(strategy="mean")
        elif model_type == "linear":
            model = make_pipeline(
                StandardScaler(),
                LinearRegression(),
            )
        elif model_type == "polynomial":
            model = make_pipeline(
                StandardScaler(),
                PolynomialFeatures(
                    degree=parameter,
                    include_bias=False,
                ),
                LinearRegression(),
            )
        else:
            raise ValueError(f"Jenis model tidak dikenal: {model_type}")

    model.fit(X_train, target_train)
    return model.predict(X_predict)


def calculate_metrics(actual, predicted, normalization_range):
    rmse = float(np.sqrt(mean_squared_error(actual, predicted)))

    return {
        "MAE (m)": float(mean_absolute_error(actual, predicted)),
        "RMSE (m)": rmse,
        "R2": float(r2_score(actual, predicted)),
        "NRMSE (%)": (
            float(rmse / normalization_range * 100)
            if normalization_range > 0 else np.nan
        ),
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
    test = series.iloc[validation_end:].copy()

    if min(len(train), len(validation), len(test)) == 0:
        raise ValueError(f"Data {location} tidak cukup untuk pembagian 70/15/15.")

    y_train = train["MSL"].to_numpy()
    y_validation = validation["MSL"].to_numpy()

    validation_results = []

    # Evaluasi seluruh kandidat hanya menggunakan train dan validation.
    for candidate in build_candidates():
        try:
            predictions = fit_predict_candidate(
                candidate,
                train,
                y_train,
                validation["Date"],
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
                "Model": candidate[0],
                "Kelompok Model": family,
                "Validation RMSE (m)": rmse,
                "Candidate": candidate,
            })

        except Exception as error:
            warnings.warn(f"{location} - {candidate[0]} gagal: {error}")

    if not validation_results:
        raise RuntimeError(f"Tidak ada model yang berhasil untuk {location}.")

    # Pilih satu konfigurasi terbaik untuk setiap kelompok berdasarkan validation.
    family_best = {}

    for item in sorted(
        validation_results,
        key=lambda x: x["Validation RMSE (m)"],
    ):
        family = item["Kelompok Model"]
        if family not in family_best:
            family_best[family] = item

    best_overall = min(
        validation_results,
        key=lambda x: x["Validation RMSE (m)"],
    )

    # Gabungkan train dan validation untuk pelatihan akhir.
    train_validation = pd.concat(
        [train, validation],
        ignore_index=True,
    )
    y_train_validation = train_validation["MSL"].to_numpy()

    training_range = float(
        train_validation["MSL"].max() - train_validation["MSL"].min()
    )

    # Setiap kelompok model diuji satu kali pada test.
    test_rows = []
    test_predictions_by_model = {}

    for family, item in family_best.items():
        candidate = item["Candidate"]

        predictions = fit_predict_candidate(
            candidate,
            train_validation,
            y_train_validation,
            test["Date"],
        )

        test_predictions_by_model[candidate[0]] = predictions

        metrics = calculate_metrics(
            test["MSL"].to_numpy(),
            predictions,
            training_range,
        )

        metrics.update({
            "Lokasi": location,
            "Kelompok Model": family,
            "Model": candidate[0],
            "Validation RMSE (m)": item["Validation RMSE (m)"],
            "Jumlah Train": len(train),
            "Jumlah Validation": len(validation),
            "Jumlah Test": len(test),
            "Rentang MSL Train+Validation (m)": training_range,
        })

        test_rows.append(metrics)

        print(
            f"{family}: Test RMSE={metrics['RMSE (m)']:.5f} m | "
            f"MAE={metrics['MAE (m)']:.5f} m | "
            f"R2={metrics['R2']:.5f}"
        )

    # Grafik hanya untuk model terbaik berdasarkan validation.
    selected_name = best_overall["Model"]
    selected_predictions = test_predictions_by_model[selected_name]

    plot_data = pd.DataFrame({
        "Date": test["Date"].to_numpy(),
        "Aktual": test["MSL"].to_numpy(),
        "Prediksi": selected_predictions,
        "Residual": test["MSL"].to_numpy() - selected_predictions,
    })

    zoom_end = plot_data["Date"].iloc[0] + pd.Timedelta(days=3)
    zoom_data = plot_data[plot_data["Date"] < zoom_end]

    figure = go.Figure()
    figure.add_trace(go.Scatter(
        x=zoom_data["Date"],
        y=zoom_data["Aktual"],
        mode="lines",
        name="Aktual",
    ))
    figure.add_trace(go.Scatter(
        x=zoom_data["Date"],
        y=zoom_data["Prediksi"],
        mode="lines",
        name="Prediksi",
    ))
    figure.update_layout(
        title=f"{location} - {selected_name} - Aktual vs Prediksi",
        xaxis_title="Waktu",
        yaxis_title="MSL (m)",
        hovermode="x unified",
    )
    figure.write_html(
        REPORT_DIR / f"{location.lower()}_actual_vs_prediction.html"
    )

    residual_figure = go.Figure()
    residual_figure.add_trace(go.Scatter(
        x=plot_data["Date"],
        y=plot_data["Residual"],
        mode="lines",
        name="Residual",
    ))
    residual_figure.add_hline(y=0, line_dash="dash")
    residual_figure.update_layout(
        title=f"{location} - {selected_name} - Residual Test",
        xaxis_title="Waktu",
        yaxis_title="Residual (m)",
        hovermode="x unified",
    )
    residual_figure.write_html(
        REPORT_DIR / f"{location.lower()}_residual.html"
    )

    selection_rows = []

    for item in validation_results:
        family = item["Kelompok Model"]
        selection_rows.append({
            "Lokasi": location,
            "Kelompok Model": family,
            "Model": item["Model"],
            "Validation RMSE (m)": item["Validation RMSE (m)"],
            "Terpilih dalam Kelompok": (
                item["Model"] == family_best[family]["Model"]
            ),
            "Pemenang Validation Keseluruhan": (
                item["Model"] == best_overall["Model"]
            ),
        })

    print(f"\n=== {location} ===")
    print(
        f"Train: {len(train)} | Validation: {len(validation)} | "
        f"Test: {len(test)}"
    )
    print(f"Pemenang validation: {selected_name}")
    print(
        f"Validation RMSE: "
        f"{best_overall['Validation RMSE (m)']:.5f} m"
    )

    return test_rows, selection_rows

def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    all_data = load_all_locations()
    metrics_rows = []
    selection_rows = []

    for location, data in all_data.items():
        series = data[0]
        metrics, selections = evaluate_location(location, series)
        metrics_rows.extend(metrics)
        selection_rows.extend(selections)

    metrics_df = pd.DataFrame(metrics_rows)
    selections_df = pd.DataFrame(selection_rows)

    metrics_df.to_csv(
        REPORT_DIR / "test_metrics.csv",
        index=False,
        encoding="utf-8-sig",
    )
    selections_df.to_csv(
        REPORT_DIR / "validation_model_selection.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print("\n=== RINGKASAN HASIL TEST ===")
    print(metrics_df[
        ["Lokasi", "Kelompok Model", "Model", "MAE (m)", "RMSE (m)", "R2", "NRMSE (%)"]
    ].to_string(index=False))

    print(f"\nSemua hasil tersimpan di: {REPORT_DIR}")


if __name__ == "__main__":
    main()
