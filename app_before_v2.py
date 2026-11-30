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


CHART_COLORS = {
    "primary": "#3B6FE0",
    "text": "#172033",
    "muted": "#526078",
    "grid": "#E8EBF0",
    "surface": "#FFFFFF",
}


def style_figure(fig, height=400, unified_hover=True):
    """Menerapkan gaya visual seragam pada grafik Plotly."""
    fig.update_layout(
        template="plotly_white",
        height=height,
        font=dict(
            family="Inter, sans-serif",
            size=13,
            color=CHART_COLORS["text"],
        ),
        paper_bgcolor=CHART_COLORS["surface"],
        plot_bgcolor=CHART_COLORS["surface"],
        margin=dict(l=12, r=12, t=24, b=12),
        hovermode="x unified" if unified_hover else "closest",
        hoverlabel=dict(
            bgcolor="#FFFFFF",
            bordercolor=CHART_COLORS["grid"],
            font=dict(
                family="Inter, sans-serif",
                size=13,
                color=CHART_COLORS["text"],
            ),
            align="left",
        ),
        modebar=dict(
            bgcolor="rgba(255,255,255,0.9)",
            color=CHART_COLORS["muted"],
            activecolor=CHART_COLORS["primary"],
        ),
        legend=dict(
            orientation="h",
            y=1.08,
            x=0,
        ),
    )

    fig.update_xaxes(
        showgrid=False,
        linecolor=CHART_COLORS["grid"],
        tickfont=dict(color=CHART_COLORS["muted"]),
        title_font=dict(color=CHART_COLORS["muted"]),
        title_standoff=12,
        automargin=True,
    )

    fig.update_yaxes(
        gridcolor="#F0F2F6",
        zeroline=False,
        linecolor="rgba(0,0,0,0)",
        tickfont=dict(color=CHART_COLORS["muted"]),
        title_font=dict(color=CHART_COLORS["muted"]),
        title_standoff=12,
        automargin=True,
    )

    return fig


PLOT_CONFIG = {
    "displaylogo": False,
    "displayModeBar": "hover",
    "modeBarButtonsToRemove": [
        "lasso2d",
        "select2d",
        "autoScale2d",
    ],
    "toImageButtonOptions": {
        "format": "png",
        "scale": 2,
    },
}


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

    col1.metric("Data Historis", f"{len(series):,} baris")
    col2.metric("Interval Data", "10 menit")
    col3.metric("RMSE Model", format_height(evaluation["rmse"]))
    col4.metric("R² Model", f"{evaluation['r2']:.4f}")

    st.markdown("### Riwayat ketinggian air")

    view_label = st.segmented_control(
        "Rentang tampilan",
        ["7 hari terakhir", "30 hari terakhir", "Semua data"],
        default="7 hari terakhir",
        key="history_view",
    )

    plot_df = series.sort_values("Date").copy()
    latest_date = plot_df["Date"].max()

    if view_label == "7 hari terakhir":
        plot_df = plot_df[
            plot_df["Date"] >= latest_date - pd.Timedelta(days=7)
        ]
    elif view_label == "30 hari terakhir":
        plot_df = plot_df[
            plot_df["Date"] >= latest_date - pd.Timedelta(days=30)
        ]
    else:
        plot_df = (
            plot_df.set_index("Date")["MSL"]
            .resample("1h")
            .mean()
            .reset_index()
        )

    history_chart = px.line(
        plot_df,
        x="Date",
        y="MSL",
        labels={
            "Date": "Waktu",
            "MSL": "Ketinggian air (m)",
        },
    )
    history_chart.update_traces(
        line=dict(color=CHART_COLORS["primary"], width=1.8),
        hovertemplate="%{y:.2f} m<extra></extra>",
    )
    history_chart.update_layout(showlegend=False)
    history_chart.update_xaxes(
        tickformat="%d %b",
        hoverformat="%d %b %Y, %H:%M",
    )
    history_chart.add_hline(
        y=0,
        line_dash="dot",
        line_color="#AAB2C0",
        line_width=1,
    )

    style_figure(history_chart, height=390)
    st.plotly_chart(
        history_chart,
        width="stretch",
        theme=None,
        config=PLOT_CONFIG,
    )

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
        line=dict(color=CHART_COLORS["primary"], width=2),
        hovertemplate="%{y:.3f} m<extra></extra>",
    )
    prediction_chart.update_layout(showlegend=False)
    prediction_chart.update_xaxes(
        tickformat="%d %b",
        hoverformat="%d %b %Y, %H:%M",
    )
    prediction_chart.add_hline(
        y=0,
        line_dash="dot",
        line_color="#AAB2C0",
        line_width=1,
    )

    style_figure(prediction_chart, height=430)
    st.plotly_chart(
        prediction_chart,
        width="stretch",
        theme=None,
        config=PLOT_CONFIG,
    )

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
    else:
        start_date = date_range
        end_date = date_range

    filtered = series[
        series["Date"].dt.date.between(start_date, end_date)
    ]

    if start_date == end_date:
        st.caption(f"Menampilkan data tanggal {start_date:%d %B %Y}.")
    else:
        st.caption(
            f"Menampilkan data {start_date:%d %B %Y} "
            f"sampai {end_date:%d %B %Y}."
        )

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
        color_discrete_sequence=[CHART_COLORS["primary"]],
        labels={"RMSE (m)": "RMSE (meter)"},
    )
    metric_chart.update_traces(
        marker_line_width=0,
        hovertemplate="%{x}<br>RMSE: %{y:.4f} m<extra></extra>",
    )
    metric_chart.update_layout(
        showlegend=False,
        bargap=0.45,
    )

    style_figure(metric_chart, height=350, unified_hover=False)
    st.plotly_chart(
        metric_chart,
        width="stretch",
        theme=None,
        config=PLOT_CONFIG,
    )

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
