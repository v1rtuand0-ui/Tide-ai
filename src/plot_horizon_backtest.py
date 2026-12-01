from pathlib import Path

import pandas as pd
import plotly.express as px

ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "reports" / "horizon_backtest"
INPUT_FILE = REPORT_DIR / "horizon_backtest_summary.csv"

HORIZON_ORDER = ["1 hari", "3 hari", "7 hari", "30 hari"]
MODEL_ORDER = ["4 Komponen", "11 Komponen"]


def main():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Laporan tidak ditemukan: {INPUT_FILE}")

    df = pd.read_csv(INPUT_FILE)

    required = {"Lokasi", "Model", "Horizon", "RMSE_Rata_Rata"}
    missing = required - set(df.columns)

    if missing:
        raise ValueError(f"Kolom laporan tidak lengkap: {sorted(missing)}")

    for location in ["Batam", "Karimun", "Natuna"]:
        subset = df[df["Lokasi"] == location].copy()

        if subset.empty:
            raise ValueError(f"Data {location} tidak ditemukan.")

        fig = px.bar(
            subset,
            x="Horizon",
            y="RMSE_Rata_Rata",
            color="Model",
            barmode="group",
            category_orders={
                "Horizon": HORIZON_ORDER,
                "Model": MODEL_ORDER,
            },
            text_auto=".4f",
            title=f"Perbandingan RMSE Model Pasang Surut - {location}",
            labels={
                "Horizon": "Horizon Prediksi",
                "RMSE_Rata_Rata": "RMSE rata-rata (meter)",
                "Model": "Konfigurasi Model",
            },
        )

        fig.update_layout(
            template="plotly_white",
            title_x=0.5,
            legend_title_text="Model",
            yaxis_title="RMSE (m)",
            xaxis_title="Horizon Prediksi",
            font=dict(size=13),
        )

        fig.update_traces(textposition="outside")
        output = REPORT_DIR / f"{location.lower()}_horizon_rmse.html"
        fig.write_html(output, include_plotlyjs=True)
        print(f"Grafik tersimpan: {output.name}")

    print("\nSemua grafik berhasil dibuat.")


if __name__ == "__main__":
    main()
