import pandas as pd


def summarize_daily_tides(forecast: pd.DataFrame) -> pd.DataFrame:
    required = {"Waktu", "Lokasi", "Prediksi MSL (m)"}

    if not required.issubset(forecast.columns):
        raise ValueError(
            f"Kolom wajib tidak lengkap: {required}"
        )

    df = forecast.copy()
    df["Waktu"] = pd.to_datetime(df["Waktu"])
    df["Tanggal"] = df["Waktu"].dt.date

    rows = []

    for date, group in df.groupby("Tanggal"):
        high = group.loc[group["Prediksi MSL (m)"].idxmax()]
        low = group.loc[group["Prediksi MSL (m)"].idxmin()]

        rows.append({
            "Tanggal": date,
            "Lokasi": group["Lokasi"].iloc[0],
            "Waktu Pasang Tertinggi": high["Waktu"],
            "Ketinggian Pasang (m)": high["Prediksi MSL (m)"],
            "Waktu Surut Terendah": low["Waktu"],
            "Ketinggian Surut (m)": low["Prediksi MSL (m)"],
        })

    return pd.DataFrame(rows)
