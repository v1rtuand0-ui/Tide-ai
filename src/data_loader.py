from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Folder dataset dicari berurutan. Yang pertama ditemukan dipakai:
#   1. <proyek>/data/          <- disarankan, ikut ter-deploy bersama proyek
#   2. <folder induk proyek>/  <- lokasi lama (kompatibel dengan versi sebelumnya)
DATA_DIRS = [PROJECT_ROOT / "data", PROJECT_ROOT.parent]

LOCATION_FILES = {
    "Batam": {
        "series": Path("batam") / "(Batam) chart_data.csv",
        "high_low": Path("batam") / "(Batam) pasang_surut.csv",
    },
    "Karimun": {
        "series": Path("karimun") / "(Tj. Balai karimun) chart_data.csv",
        "high_low": Path("karimun") / "(Tj. Balai karimun) pasang_surut.csv",
    },
    "Natuna": {
        "series": Path("natuna") / "(natuna) chart_data.csv",
        "high_low": Path("natuna") / "(natuna) pasang_surut.csv",
    },
}


def _find_file(relative_path: Path) -> Path:
    for base in DATA_DIRS:
        candidate = base / relative_path
        if candidate.is_file():
            return candidate

    searched = ", ".join(str(base / relative_path) for base in DATA_DIRS)
    raise FileNotFoundError(f"File dataset tidak ditemukan. Dicari di: {searched}")


def load_location_data(location: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load BMKG Data Series and Data HL for one location."""

    if location not in LOCATION_FILES:
        raise ValueError(
            f"Lokasi '{location}' tidak dikenal. "
            f"Pilihan: {', '.join(LOCATION_FILES)}"
        )

    files = LOCATION_FILES[location]
    series = pd.read_csv(_find_file(files["series"]), encoding="utf-8-sig")
    high_low = pd.read_csv(_find_file(files["high_low"]), encoding="utf-8-sig")

    required_series = {"Date", "EST", "MSL", "LAT"}
    required_high_low = {"Waktu", "Ketinggian (m)", "Jenis"}

    if not required_series.issubset(series.columns):
        raise ValueError(
            f"Kolom Data Series {location} tidak lengkap: {list(series.columns)}"
        )

    if not required_high_low.issubset(high_low.columns):
        raise ValueError(
            f"Kolom Data HL {location} tidak lengkap: {list(high_low.columns)}"
        )

    series["Date"] = pd.to_datetime(series["Date"], errors="coerce")
    high_low["Waktu"] = pd.to_datetime(high_low["Waktu"], errors="coerce")

    for column in ("EST", "MSL", "LAT"):
        series[column] = pd.to_numeric(series[column], errors="coerce")

    high_low["Ketinggian (m)"] = pd.to_numeric(
        high_low["Ketinggian (m)"], errors="coerce"
    )

    if series[["Date", "MSL"]].isna().any().any():
        raise ValueError(f"Data Series {location} memiliki waktu/MSL tidak valid.")

    if high_low[["Waktu", "Ketinggian (m)", "Jenis"]].isna().any().any():
        raise ValueError(f"Data HL {location} memiliki data yang tidak valid.")

    series = series.sort_values("Date").reset_index(drop=True)
    high_low = high_low.sort_values("Waktu").reset_index(drop=True)

    return series, high_low


def load_all_locations() -> dict:
    """Load all locations (dipakai oleh src/train.py)."""

    return {location: load_location_data(location) for location in LOCATION_FILES}
