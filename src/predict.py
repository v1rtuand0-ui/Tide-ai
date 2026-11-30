from pathlib import Path

import joblib
import pandas as pd

from src.model import predict_harmonic

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_ROOT / "models"

FORECAST_OPTIONS = {
    "Besok": 1,
    "3 Hari": 3,
    "7 Hari": 7,
    "1 Bulan": 30,
}

LOCATION_FILES = {
    "Batam": "tidecast_batam_v1.joblib",
    "Karimun": "tidecast_karimun_v1.joblib",
    "Natuna": "tidecast_natuna_v1.joblib",
}


def load_model(location: str) -> dict:
    if location not in LOCATION_FILES:
        raise ValueError(
            f"Lokasi tidak tersedia: {location}. "
            f"Pilihan: {list(LOCATION_FILES)}"
        )

    path = MODEL_DIR / LOCATION_FILES[location]

    if not path.exists():
        raise FileNotFoundError(f"Model tidak ditemukan: {path}")

    return joblib.load(path)


def generate_forecast(location: str, days: int = 1) -> pd.DataFrame:
    """
    Generate tide-height forecasts at 10-minute intervals.

    Available horizons: 1, 3, 7, or 30 days.
    Forecast starts immediately after the last training timestamp.
    """

    if days not in (1, 3, 7, 30):
        raise ValueError("Pilihan prediksi hanya 1, 3, 7, atau 30 hari.")

    artifact = load_model(location)

    last_timestamp = pd.Timestamp(artifact["trained_until"])
    interval_minutes = artifact["frequency_minutes"]

    start_time = last_timestamp + pd.Timedelta(
        minutes=interval_minutes
    )

    total_points = days * 24 * 60 // interval_minutes

    timestamps = pd.date_range(
        start=start_time,
        periods=total_points,
        freq=f"{interval_minutes}min",
    )

    predictions = predict_harmonic(
        artifact,
        pd.Series(timestamps),
    )

    forecast = pd.DataFrame({
        "Waktu": timestamps,
        "Lokasi": location,
        "Prediksi MSL (m)": predictions,
    })

    return forecast


if __name__ == "__main__":
    for location in LOCATION_FILES:
        forecast = generate_forecast(location, days=1)

        print(f"\n=== {location.upper()} ===")
        print("Jumlah prediksi:", len(forecast))
        print("Mulai          :", forecast["Waktu"].iloc[0])
        print("Selesai        :", forecast["Waktu"].iloc[-1])
        print("Minimum MSL    :", round(forecast["Prediksi MSL (m)"].min(), 4))
        print("Maksimum MSL   :", round(forecast["Prediksi MSL (m)"].max(), 4))
