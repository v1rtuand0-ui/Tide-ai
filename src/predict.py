from pathlib import Path

import joblib
import pandas as pd

from src.model import predict_harmonic

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_ROOT / "models"

# Batam, Karimun, dan Natuna seluruhnya berada di zona WIB (UTC+7).
TIMEZONE = "Asia/Jakarta"

FORECAST_OPTIONS = {
    "24 Jam": 1,
    "3 Hari": 3,
    "7 Hari": 7,
    "30 Hari": 30,
}

LOCATION_FILES = {
    "Batam": "tidecast_batam_v1.joblib",
    "Karimun": "tidecast_karimun_v1.joblib",
    "Natuna": "tidecast_natuna_v1.joblib",
}


def now_wib() -> pd.Timestamp:
    """Waktu sekarang di WIB (tanpa tz), dibulatkan ke bawah per 10 menit.

    Server cloud umumnya memakai UTC, jadi pd.Timestamp.now() polos akan
    selisih 7 jam dari waktu setempat.
    """
    return pd.Timestamp.now(tz=TIMEZONE).tz_localize(None).floor("10min")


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


def generate_forecast(
    location: str,
    days: int = 1,
    start: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Prediksi ketinggian air per 10 menit, mulai dari `start` (default: sekarang WIB).

    Model harmonik bisa dievaluasi di waktu mana pun, jadi prediksi selalu
    relevan dengan hari ini, tidak terkunci di akhir data latih.
    """

    if days not in FORECAST_OPTIONS.values():
        raise ValueError("Pilihan prediksi hanya 1, 3, 7, atau 30 hari.")

    artifact = load_model(location)
    interval_minutes = artifact["frequency_minutes"]

    start_time = pd.Timestamp(start) if start is not None else now_wib()
    total_points = days * 24 * 60 // interval_minutes

    timestamps = pd.date_range(
        start=start_time,
        periods=total_points,
        freq=f"{interval_minutes}min",
    )

    predictions = predict_harmonic(artifact, pd.Series(timestamps))

    return pd.DataFrame({
        "Waktu": timestamps,
        "Lokasi": location,
        "Prediksi MSL (m)": predictions,
    })
