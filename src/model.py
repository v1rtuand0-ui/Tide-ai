import numpy as np
import pandas as pd

from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# Periode harmonik dalam jam.
HARMONIC_CONFIGS = {
    "Semidiurnal": [12.421],
    "Diurnal + Semidiurnal": [23.934, 12.421],
    "Empat Komponen Periodik": [23.934, 12.421, 12.0, 25.819],
}


def create_harmonic_features(
    timestamps: pd.Series,
    periods: list[float],
    reference_time: pd.Timestamp,
) -> np.ndarray:
    """Create sine and cosine features from timestamps."""

    elapsed_hours = (
        (timestamps - reference_time).dt.total_seconds().to_numpy() / 3600
    )

    features = []

    for period in periods:
        angle = 2 * np.pi * elapsed_hours / period
        features.append(np.sin(angle))
        features.append(np.cos(angle))

    return np.column_stack(features)


def evaluate_harmonic_models(
    series: pd.DataFrame,
    train_ratio: float = 0.8,
    alpha: float = 1.0,
) -> tuple[pd.DataFrame, dict]:
    """Train and compare harmonic regression configurations chronologically."""

    df = series[["Date", "MSL"]].copy()
    df = df.sort_values("Date").reset_index(drop=True)

    if df.isna().any().any():
        raise ValueError("Data Date atau MSL mengandung nilai kosong.")

    if not 0 < train_ratio < 1:
        raise ValueError("train_ratio harus di antara 0 dan 1.")

    split_index = int(len(df) * train_ratio)

    if split_index < 1 or split_index >= len(df):
        raise ValueError("Jumlah data tidak cukup untuk pembagian train/test.")

    train = df.iloc[:split_index].copy()
    test = df.iloc[split_index:].copy()

    reference_time = train["Date"].iloc[0]

    y_train = train["MSL"].to_numpy()
    y_test = test["MSL"].to_numpy()

    results = []
    fitted_models = {}

    for model_name, periods in HARMONIC_CONFIGS.items():
        X_train = create_harmonic_features(
            train["Date"], periods, reference_time
        )
        X_test = create_harmonic_features(
            test["Date"], periods, reference_time
        )

        model = Ridge(alpha=alpha)
        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        mae = mean_absolute_error(y_test, predictions)
        rmse = np.sqrt(mean_squared_error(y_test, predictions))
        r2 = r2_score(y_test, predictions)

        results.append({
            "Model": model_name,
            "Komponen": len(periods),
            "MAE (m)": mae,
            "RMSE (m)": rmse,
            "R2": r2,
        })

        fitted_models[model_name] = {
            "model": model,
            "periods": periods,
            "reference_time": reference_time,
            "train_end": train["Date"].iloc[-1],
            "test_start": test["Date"].iloc[0],
            "metrics": {
                "mae": mae,
                "rmse": rmse,
                "r2": r2,
            },
            "test_predictions": predictions,
            "test_actual": y_test,
            "test_timestamps": test["Date"].to_numpy(),
        }

    results_df = pd.DataFrame(results).sort_values(
        "RMSE (m)"
    ).reset_index(drop=True)

    return results_df, fitted_models


def predict_harmonic(
    model_artifact: dict,
    timestamps: pd.Series,
) -> np.ndarray:
    """Generate predictions using a fitted harmonic model."""

    features = create_harmonic_features(
        pd.Series(pd.to_datetime(timestamps)),
        model_artifact["periods"],
        model_artifact["reference_time"],
    )

    return model_artifact["model"].predict(features)
