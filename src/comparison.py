from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from src.compare import (
    ALL_HARMONIC_CONFIGS,
    build_candidates,
    fit_predict_candidate,
)
from src.data_loader import load_location_data


@st.cache_data
def load_comparison_data(location: str):
    series, _ = load_location_data(location)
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

    y_train = train["MSL"].to_numpy()
    y_validation = validation["MSL"].to_numpy()

    validation_results = []

    for candidate in build_candidates():
        try:
            predictions = fit_predict_candidate(
                candidate,
                train,
                y_train,
                validation["Date"],
            )
            rmse = float(
                np.sqrt(np.mean((y_validation - predictions) ** 2))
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
        raise ValueError("Tidak ada kandidat model yang berhasil dievaluasi.")

    family_best = {}
    for item in sorted(
        validation_results,
        key=lambda x: x["Validation RMSE (m)"],
    ):
        family = item["Kelompok Model"]
        if family not in family_best:
            family_best[family] = item

    train_validation = pd.concat(
        [train, validation],
        ignore_index=True,
    )
    y_train_validation = train_validation["MSL"].to_numpy()

    prediction_data = pd.DataFrame({
        "Date": test["Date"].to_numpy(),
        "Aktual": test["MSL"].to_numpy(),
    })

    metric_rows = []

    for family, item in family_best.items():
        predictions = fit_predict_candidate(
            item["Candidate"],
            train_validation,
            y_train_validation,
            test["Date"],
        )
        prediction_data[family] = predictions

        actual = test["MSL"].to_numpy()
        rmse = float(np.sqrt(np.mean((actual - predictions) ** 2)))
        mae = float(np.mean(np.abs(actual - predictions)))
        ss_res = float(np.sum((actual - predictions) ** 2))
        ss_tot = float(np.sum((actual - actual.mean()) ** 2))
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")

        training_range = float(
            train_validation["MSL"].max()
            - train_validation["MSL"].min()
        )
        nrmse = (
            rmse / training_range * 100
            if training_range > 0 else float("nan")
        )

        metric_rows.append({
            "Kelompok Model": family,
            "Model": item["Model"],
            "MAE (m)": mae,
            "RMSE (m)": rmse,
            "R2": r2,
            "NRMSE (%)": nrmse,
            "Validation RMSE (m)": item["Validation RMSE (m)"],
        })

    metrics = pd.DataFrame(metric_rows).sort_values(
        "RMSE (m)"
    ).reset_index(drop=True)

    metadata = {
        "train_rows": len(train),
        "validation_rows": len(validation),
        "test_rows": len(test),
        "train_start": train["Date"].iloc[0],
        "train_end": train["Date"].iloc[-1],
        "fit_end": train_validation["Date"].iloc[-1],
        "test_start": test["Date"].iloc[0],
        "test_end": test["Date"].iloc[-1],
    }

    return metrics, prediction_data, train_validation, test, metadata


def polynomial_degree_comparison(
    train_validation: pd.DataFrame,
    test: pd.DataFrame,
    degree: int,
):
    reference_time = train_validation["Date"].iloc[0]

    def elapsed_hours(dates):
        return (
            (pd.to_datetime(dates) - reference_time)
            .dt.total_seconds()
            .to_numpy() / 3600.0
        ).reshape(-1, 1)

    model = make_pipeline(
        StandardScaler(),
        PolynomialFeatures(degree=degree, include_bias=False),
        LinearRegression(),
    )

    X_train = elapsed_hours(train_validation["Date"])
    X_test = elapsed_hours(test["Date"])

    model.fit(X_train, train_validation["MSL"].to_numpy())
    predictions = model.predict(X_test)

    actual = test["MSL"].to_numpy()
    rmse = float(np.sqrt(np.mean((actual - predictions) ** 2)))
    mae = float(np.mean(np.abs(actual - predictions)))

    ss_res = float(np.sum((actual - predictions) ** 2))
    ss_tot = float(np.sum((actual - actual.mean()) ** 2))
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")

    return predictions, {"mae": mae, "rmse": rmse, "r2": r2}


