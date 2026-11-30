from pathlib import Path

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.data_loader import load_all_locations
from src.predict import generate_forecast, load_model
from src.forecast_summary import summarize_daily_tides
from src.model import evaluate_harmonic_models


ROOT = Path(__file__).resolve().parent

st.set_page_config(
    page_title="TideCast AI",
    page_icon="🌊",
    layout="wide",
    initial_sidebar_state="expanded",
)


def load_css():
    css_path = ROOT / "assets" / "css" / "style.css"
    if css_path.exists():
        st.markdown(
            f"<style>{css_path.read_text(encoding='utf-8-sig')}</style>",
            unsafe_allow_html=True,
        )


@st.cache_data
def get_historical_data():
    return load_all_locations()


@st.cache_data
def get_forecast(location, days):
    return generate_forecast(location, days)


@st.cache_data
def get_evaluation(location):
    data = get_historical_data()
    series, _ = data[location]
    results, _ = evaluate_harmonic_models(series)
    return results


def format_height(value):
    return f"{value:.3f} m"


load_css()

LOCATIONS = ["Batam", "Karimun", "Natuna"]
HORIZONS = {
    "Besok": 1,
    "3 Hari": 3,
    "7 Hari": 7,
    "1 Bulan": 30,
}

historical_data = get_historical_data()

with st.sidebar:
    st.markdown("# 🌊 TideCast AI")
    st.caption("Intelligent Tide Prediction")
    st.divider()

    selected_location = st.selectbox(
        "Lokasi pemantauan",
        LOCATIONS,
        index=0,
    )

    st.markdown("---")
    st.caption("SUMBER DATA")
    st.markdown("BMKG")
    st.caption("30 September – 30 November 2026")
    st.divider()
    st.caption("TideCast AI · UMRAH")
    st.caption("Versi 1.0")

st.title("TideCast AI")
st.markdown(
    "Dashboard prediksi pasang surut laut berbasis "
    "regresi harmonik untuk wilayah Kepulauan Riau."
)

st.markdown(
    f"""
    <div style="
        display:inline-flex;
        align-items:center;
        gap:8px;
        background:#FFFFFF;
        border:1px solid #E8EBF0;
        border-radius:999px;
        padding:8px 14px;
        font-size:12px;
        font-weight:600;
        color:#526078;
        margin-bottom:20px;
    ">
        <span style="color:#0E9AA7;">●</span>
        {selected_location}, Indonesia
        <span style="color:#A0A8B7;">|</span>
        Data terakhir 30 November 2026
    </div>
    """,
    unsafe_allow_html=True,
)

tab_overview, tab_prediction, tab_explorer, tab_evaluation, tab_about = st.tabs(
    [
        "Overview",
        "Tide Prediction",
        "Data Explorer",
        "Model Evaluation",
        "About",
    ]
)


with tab_overview:
    st.subheader("Overview")
    st.write(f"Ringkasan data dan model untuk wilayah {selected_location}.")

    series, high_low = historical_data[selected_location]
    artifact = load_model(selected_location)
    evaluation = artifact["evaluation"]

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Data Historis", f"{len(series):,}", "baris")
    col2.metric("Interval Data", "10 menit")
    col3.metric("RMSE Model", format_height(evaluation["rmse"]))
    col4.metric("R² Model", f"{evaluation['r2']:.4f}")

    st.markdown("### Riwayat ketinggian air")

    history_chart = px.line(
        series,
        x="Date",
        y="MSL",
        labels={
            "Date": "Waktu",
            "MSL": "Ketinggian air (m)",
        },
    )
    history_chart.update_traces(
        line=dict(color="#3B6FE0", width=1.5)
    )
    history_chart.update_layout(
        font=dict(family="Inter", color="#172033"),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(gridcolor="#EEF0F4", linecolor="#E8EBF0"),
        yaxis=dict(gridcolor="#EEF0F4", linecolor="#E8EBF0"),
        height=390,
        template="plotly_white",
        margin=dict(l=10, r=10, t=25, b=10),
        hovermode="x unified",
    )
    st.plotly_chart(history_chart, use_container_width=True, theme=None)

    st.markdown("### Informasi dataset")
    info1, info2, info3 = st.columns(3)
    info1.metric("Tanggal awal", series["Date"].min().strftime("%d %b %Y"))
    info2.metric("Tanggal akhir", series["Date"].max().strftime("%d %b %Y"))
    info3.metric("Data pasang/surut", f"{len(high_low):,} kejadian")


with tab_prediction:
    st.subheader("Tide Prediction")
    st.write("Prediksi ketinggian air berdasarkan model empat komponen periodik.")

    horizon_label = st.radio(
        "Periode prediksi",
        list(HORIZONS.keys()),
        horizontal=True,
    )
    days = HORIZONS[horizon_label]

    forecast = get_forecast(selected_location, days)
    summary = summarize_daily_tides(forecast)

    st.caption(
        f"Periode: {forecast['Waktu'].min():%d %B %Y %H:%M} "
        f"sampai {forecast['Waktu'].max():%d %B %Y %H:%M}"
    )

    min_idx = forecast["Prediksi MSL (m)"].idxmin()
    max_idx = forecast["Prediksi MSL (m)"].idxmax()

    col1, col2, col3 = st.columns(3)
    col1.metric(
        "Prediksi tertinggi",
        format_height(forecast.loc[max_idx, "Prediksi MSL (m)"]),
    )
    col2.metric(
        "Prediksi terendah",
        format_height(forecast.loc[min_idx, "Prediksi MSL (m)"]),
    )
    col3.metric("Jumlah titik", f"{len(forecast):,}")

    prediction_chart = px.line(
        forecast,
        x="Waktu",
        y="Prediksi MSL (m)",
        labels={
            "Waktu": "Waktu",
            "Prediksi MSL (m)": "Prediksi ketinggian (m)",
        },
    )
    prediction_chart.update_traces(
        line=dict(color="#3B6FE0", width=2)
    )
    prediction_chart.add_hline(
        y=0,
        line_dash="dot",
        line_color="#9AA3B2",
    )
    prediction_chart.update_layout(
        font=dict(family="Inter", color="#172033"),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(gridcolor="#EEF0F4", linecolor="#E8EBF0"),
        yaxis=dict(gridcolor="#EEF0F4", linecolor="#E8EBF0"),
        height=430,
        template="plotly_white",
        margin=dict(l=10, r=10, t=25, b=10),
        hovermode="x unified",
    )
    st.plotly_chart(prediction_chart, use_container_width=True, theme=None)

    st.markdown("### Ringkasan harian")
    st.dataframe(
        summary,
        use_container_width=True,
        hide_index=True,
    )

    csv = forecast.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Unduh hasil prediksi CSV",
        data=csv,
        file_name=f"tidecast_{selected_location.lower()}_{days}_hari.csv",
        mime="text/csv",
    )

    st.info(
        "Prediksi merupakan estimasi model berdasarkan data hingga "
        "30 November 2026. Ketidakpastian dapat meningkat pada horizon "
        "prediksi yang lebih panjang."
    )


with tab_explorer:
    st.subheader("Data Explorer")
    st.write("Jelajahi data historis pasang surut.")

    series, high_low = historical_data[selected_location]

    date_min = series["Date"].min().date()
    date_max = series["Date"].max().date()

    date_range = st.date_input(
        "Rentang tanggal",
        value=(date_min, date_max),
        min_value=date_min,
        max_value=date_max,
    )

    if isinstance(date_range, tuple) and len(date_range) == 2:
        start_date, end_date = date_range
        filtered = series[
            series["Date"].dt.date.between(start_date, end_date)
        ]
    else:
        filtered = series.copy()

    st.metric("Jumlah baris ditampilkan", f"{len(filtered):,}")

    st.dataframe(
        filtered,
        use_container_width=True,
        hide_index=True,
    )

    st.download_button(
        "Unduh data historis CSV",
        data=filtered.to_csv(index=False).encode("utf-8"),
        file_name=f"tidecast_historis_{selected_location.lower()}.csv",
        mime="text/csv",
    )

    st.markdown("### Data pasang dan surut")
    st.dataframe(high_low, use_container_width=True, hide_index=True)


with tab_evaluation:
    st.subheader("Model Evaluation")
    st.write("Perbandingan konfigurasi regresi harmonik.")

    results = get_evaluation(selected_location)

    st.dataframe(
        results.style.format({
            "MAE (m)": "{:.4f}",
            "RMSE (m)": "{:.4f}",
            "R2": "{:.4f}",
        }),
        use_container_width=True,
        hide_index=True,
    )

    metric_chart = px.bar(
        results,
        x="Model",
        y="RMSE (m)",
        color="Model",
        labels={"RMSE (m)": "RMSE (meter)"},
    )
    metric_chart.update_layout(
        font=dict(family="Inter", color="#172033"),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(gridcolor="#EEF0F4", linecolor="#E8EBF0"),
        yaxis=dict(gridcolor="#EEF0F4", linecolor="#E8EBF0"),
        template="plotly_white",
        showlegend=False,
        height=350,
    )
    st.plotly_chart(metric_chart, use_container_width=True, theme=None)

    st.caption(
        "Evaluasi menggunakan pembagian kronologis 80% data latih "
        "dan 20% data uji. Model produksi kemudian dilatih ulang "
        "menggunakan seluruh data."
    )


with tab_about:
    st.subheader("Tentang TideCast AI")

    st.markdown(
        """
        **TideCast AI** merupakan aplikasi prediksi pasang surut laut
        berbasis regresi harmonik.

        ### Wilayah
        - Batam
        - Tanjung Balai Karimun
        - Natuna

        ### Sumber data
        Data pasang surut BMKG periode 30 September sampai
        30 November 2026 dengan interval 10 menit.

        ### Metodologi
        Model menggunakan empat periode sinusoidal dan kosinusoidal
        yang dipelajari menggunakan Ridge Regression.

        ### Evaluasi
        Kinerja model diukur menggunakan MAE, RMSE, dan R² pada
        pengujian kronologis.

        ### Batasan
        Model merupakan pendekatan periodik sederhana. Model belum
        memasukkan seluruh faktor meteorologi dan dinamika laut.
        Hasil prediksi, terutama untuk 30 hari, perlu ditafsirkan
        dengan memperhatikan keterbatasan tersebut.
        """
    )

    st.markdown("---")
    st.caption("TideCast AI · Artificial Intelligence Project · UMRAH")
