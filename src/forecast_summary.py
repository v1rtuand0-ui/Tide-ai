import pandas as pd
from scipy.signal import find_peaks

VALUE_COLUMN = "Prediksi MSL (m)"
EVENT_COLUMNS = ["Waktu", "Jenis", "Tinggi (m)"]


def find_tide_extremes(
    forecast: pd.DataFrame,
    prominence: float = 0.02,
) -> pd.DataFrame:
    """Cari titik pasang (puncak) dan surut (lembah) pada hasil prediksi.

    `prominence` (meter) mengabaikan riak kecil akibat pembulatan angka.
    Mengembalikan DataFrame kolom: Waktu, Jenis ("Pasang"/"Surut"), Tinggi (m).
    """

    required = {"Waktu", VALUE_COLUMN}
    if not required.issubset(forecast.columns):
        raise ValueError(f"Kolom wajib tidak lengkap: {required}")

    data = (
        forecast[["Waktu", VALUE_COLUMN]]
        .dropna()
        .assign(Waktu=lambda d: pd.to_datetime(d["Waktu"]))
        .sort_values("Waktu")
        .drop_duplicates("Waktu")
        .reset_index(drop=True)
    )

    if len(data) < 3:
        return pd.DataFrame(columns=EVENT_COLUMNS)

    values = data[VALUE_COLUMN].to_numpy()
    high_idx, _ = find_peaks(values, prominence=prominence)
    low_idx, _ = find_peaks(-values, prominence=prominence)

    events = pd.concat(
        [
            pd.DataFrame({
                "Waktu": data["Waktu"].iloc[high_idx].to_numpy(),
                "Jenis": "Pasang",
                "Tinggi (m)": values[high_idx],
            }),
            pd.DataFrame({
                "Waktu": data["Waktu"].iloc[low_idx].to_numpy(),
                "Jenis": "Surut",
                "Tinggi (m)": values[low_idx],
            }),
        ],
        ignore_index=True,
    )

    return events.sort_values("Waktu").reset_index(drop=True)[EVENT_COLUMNS]
