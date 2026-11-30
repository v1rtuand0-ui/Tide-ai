from pathlib import Path
import html

from scipy.signal import find_peaks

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


def find_next_extremes(forecast: pd.DataFrame, now: pd.Timestamp):
    """Mendeteksi titik pasang dan surut lokal setelah waktu sekarang."""
    data = forecast[["Waktu", "Prediksi MSL (m)"]].copy()
    data["Waktu"] = pd.to_datetime(data["Waktu"])
    data = data.sort_values("Waktu").drop_duplicates("Waktu")
    data = data.set_index("Waktu")["Prediksi MSL (m)"].dropna()

    if data.empty:
        return data, data

    now = pd.Timestamp(now)

    if data.index.tz is None and now.tzinfo is not None:
        now = now.tz_localize(None)
    elif data.index.tz is not None and now.tzinfo is None:
        now = now.tz_localize(data.index.tz)
    elif data.index.tz is not None and now.tzinfo is not None:
        now = now.tz_convert(data.index.tz)

    data = data[data.index >= now]

    if len(data) < 3:
        return data.iloc[0:0], data.iloc[0:0]

    values = data.to_numpy()
    high_indices, _ = find_peaks(values)
    low_indices, _ = find_peaks(-values)

    highs = data.iloc[high_indices]
    lows = data.iloc[low_indices]

    return highs, lows


def render_hero(
    location: str,
    highs: pd.Series,
    lows: pd.Series,
    day_range: float,
):
    """Menampilkan banner utama dan tiga ringkasan prediksi."""
    def extreme_value(series):
        if series.empty:
            return "Belum tersedia", "Tidak ditemukan dalam periode prediksi"

        timestamp = series.index[0]
        value = series.iloc[0]

        return (
            f"{value:.3f} m",
            timestamp.strftime("%d %b %Y ? %H:%M"),
        )

    high_value, high_time = extreme_value(highs)
    low_value, low_time = extreme_value(lows)

    location_safe = html.escape(str(location))

    st.markdown(
        f"""
        <section class="hero">
            <div class="hero-top">
                <div>
                    <h1>TideCast AI</h1>
                    <p>
                        Sistem prediksi pasang surut laut berbasis
                        regresi harmonik untuk wilayah Kepulauan Riau.
                    </p>
                </div>
                <div class="hero-badge">
                    ? {location_safe}, Indonesia ? Data hingga 30 Nov 2026
                </div>
            </div>
            <div class="hero-kpis">
                <div class="hero-kpi">
                    <div class="k-label">Pasang berikutnya</div>
                    <div class="k-value">{high_value}</div>
                    <div class="k-sub">{high_time}</div>
                </div>
                <div class="hero-kpi">
                    <div class="k-label">Surut berikutnya</div>
                    <div class="k-value">{low_value}</div>
                    <div class="k-sub">{low_time}</div>
                </div>
                <div class="hero-kpi">
                    <div class="k-label">Rentang prediksi 24 jam</div>
                    <div class="k-value">{day_range:.3f} m</div>
                    <div class="k-sub">Selisih maksimum dan minimum</div>
                </div>
            </div>
        </section>
        """,
        unsafe_allow_html=True,
    )


def render_agenda(highs: pd.Series, lows: pd.Series, date):
    """Menampilkan jadwal titik pasang dan surut pada tanggal terpilih."""
    events = []

    for kind, series in (("high", highs), ("low", lows)):
        for timestamp, value in series.items():
            if timestamp.date() == date:
                events.append((timestamp, kind, value))

    events.sort(key=lambda item: item[0])

    if not events:
        st.caption("Belum ada titik pasang atau surut pada tanggal ini.")
        return

    for timestamp, kind, value in events:
        if kind == "high":
            label = "Pasang"
            symbol = "?"
        else:
            label = "Surut"
            symbol = "?"

        st.markdown(
            f"""
            <div class="agenda-item">
                <div class="agenda-icon {kind}">{symbol}</div>
                <div class="agenda-main">
                    <div class="t">{label}</div>
                    <div class="s">{timestamp.strftime("%H:%M")} ?
                        {timestamp.strftime("%d %b %Y")}</div>
                </div>
                <div class="agenda-val">{value:.3f} m</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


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
    st.markdown(
        """
        <div class="side-brand">
            <div class="side-logo">??</div>
            <div>
                <div class="side-name">TideCast AI</div>
                <div class="side-tag">Intelligent Tide Prediction</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.divider()

    st.markdown(
        '<div class="side-section">Lokasi pemantauan</div>',
        unsafe_allow_html=True,
    )
    selected_location = st.radio(
        "Pilih wilayah",
        LOCATIONS,
        index=0,
        label_visibility="collapsed",
    )

    st.markdown("---")
    st.markdown(
        '<div class="side-section">Sumber data</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        """
        <div class="side-info">
            <strong>BMKG</strong><br>
            Periode: 30 September ? 30 November 2026<br>
            Interval pengamatan: 10 menit
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.divider()
    st.caption("TideCast AI ? UMRAH")
    st.caption("Artificial Intelligence Project ? Versi 1.0")


# Prediksi satu hari digunakan untuk ringkasan pada hero.
hero_forecast = get_forecast(selected_location, 1)
hero_now = pd.Timestamp.now()

hero_highs, hero_lows = find_next_extremes(
    hero_forecast,
    hero_now,
)

hero_window = hero_forecast[
    (hero_forecast["Waktu"] >= hero_now)
    & (
        hero_forecast["Waktu"]
        < hero_now + pd.Timedelta(hours=24)
    )
]

if hero_window.empty:
    hero_day_range = 0.0
else:
    hero_day_range = (
        hero_window["Prediksi MSL (m)"].max()
        - hero_window["Prediksi MSL (m)"].min()
    )

render_hero(
    selected_location,
    hero_highs,
    hero_lows,
    hero_day_range,
)

tab_overview, tab_prediction, tab_explorer, tab_evaluation, tab_about = st.tabs(
    [
        "?? Ringkasan",
        "?? Prediksi",
        "??? Eksplorasi Data",
        "?? Evaluasi Model",
        "?? Tentang",
    ]
)



with tab_overview:
    series, high_low = historical_data[selected_location]
    artifact = load_model(selected_location)
    evaluation = artifact["evaluation"]

    st.markdown(
        f"Ringkasan kondisi data dan performa model untuk **{selected_location}**."
    )

    # KPI utama
    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Data historis", f"{len(series):,} baris")
    col2.metric("Interval pengamatan", "10 menit")
    col3.metric("RMSE model", format_height(evaluation["rmse"]))
    col4.metric("R? model", f"{evaluation['r2']:.4f}")

    st.markdown("")

    # Grafik historis dan informasi dataset
    chart_col, info_col = st.columns([2.2, 1], gap="large")

    with chart_col:
        with st.container(border=True):
            st.markdown(
                '<p class="card-title">Riwayat ketinggian air</p>'
                '<p class="card-sub">Perubahan muka air laut berdasarkan pengamatan BMKG</p>',
                unsafe_allow_html=True,
            )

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

            st.caption(
                f"Menampilkan {len(plot_df):,} titik data pada rentang terpilih."
            )

    with info_col:
        with st.container(border=True):
            st.markdown(
                '<p class="card-title">Informasi dataset</p>'
                '<p class="card-sub">Detail pengamatan wilayah</p>',
                unsafe_allow_html=True,
            )

            st.markdown("**Wilayah**")
            st.write(selected_location)

            st.divider()
            st.markdown("**Periode pengamatan**")
            st.write(
                f"{series['Date'].min():%d %b %Y}"
                f" ? {series['Date'].max():%d %b %Y}"
            )

            st.divider()
            st.markdown("**Jumlah data historis**")
            st.write(f"{len(series):,} baris")

            st.divider()
            st.markdown("**Data pasang dan surut**")
            st.write(f"{len(high_low):,} kejadian")

            st.divider()
            st.markdown("**Sumber data**")
            st.write("BMKG ? Interval 10 menit")

            st.divider()
            st.markdown("**Rentang ketinggian teramati**")
            st.write(
                f"{series['MSL'].min():.3f} ? "
                f"{series['MSL'].max():.3f} m"
            )




with tab_prediction:
    st.markdown(
        "Perkiraan perubahan muka air laut berdasarkan model regresi harmonik."
    )

    horizon_label = st.segmented_control(
        "Periode prediksi",
        list(HORIZONS.keys()),
        default="Besok",
        key="prediction_horizon",
    )

    if horizon_label is None:
        horizon_label = "Besok"

    days = HORIZONS[horizon_label]
    forecast = get_forecast(selected_location, days)
    summary = summarize_daily_tides(forecast)

    now = pd.Timestamp.now()
    highs, lows = find_next_extremes(forecast, now)

    st.caption(
        f"Periode prediksi: {forecast['Waktu'].min():%d %B %Y %H:%M} "
        f"sampai {forecast['Waktu'].max():%d %B %Y %H:%M}"
    )

    # KPI prediksi
    min_idx = forecast["Prediksi MSL (m)"].idxmin()
    max_idx = forecast["Prediksi MSL (m)"].idxmax()

    col1, col2, col3 = st.columns(3)
    col1.metric(
        "Prediksi tertinggi",
        format_height(forecast.loc[max_idx, "Prediksi MSL (m)"]),
        forecast.loc[max_idx, "Waktu"].strftime("%d %b ? %H:%M"),
    )
    col2.metric(
        "Prediksi terendah",
        format_height(forecast.loc[min_idx, "Prediksi MSL (m)"]),
        forecast.loc[min_idx, "Waktu"].strftime("%d %b ? %H:%M"),
    )
    col3.metric("Jumlah titik prediksi", f"{len(forecast):,}")

    st.markdown("")

    chart_col, agenda_col = st.columns([2.2, 1], gap="large")

    with chart_col:
        with st.container(border=True):
            st.markdown(
                '<p class="card-title">Grafik prediksi pasang surut</p>'
                '<p class="card-sub">Perubahan ketinggian air sepanjang periode terpilih</p>',
                unsafe_allow_html=True,
            )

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

            if not highs.empty:
                prediction_chart.add_trace(
                    go.Scatter(
                        x=highs.index,
                        y=highs.values,
                        mode="markers",
                        name="Pasang",
                        marker=dict(
                            color="#0E9AA7",
                            size=10,
                            symbol="triangle-up",
                        ),
                        hovertemplate=(
                            "Pasang<br>%{x|%d %b %Y, %H:%M}"
                            "<br>%{y:.3f} m<extra></extra>"
                        ),
                    )
                )

            if not lows.empty:
                prediction_chart.add_trace(
                    go.Scatter(
                        x=lows.index,
                        y=lows.values,
                        mode="markers",
                        name="Surut",
                        marker=dict(
                            color="#E8833A",
                            size=10,
                            symbol="triangle-down",
                        ),
                        hovertemplate=(
                            "Surut<br>%{x|%d %b %Y, %H:%M}"
                            "<br>%{y:.3f} m<extra></extra>"
                        ),
                    )
                )

            style_figure(prediction_chart, height=420)
            prediction_chart.update_layout(
                showlegend=True,
                legend=dict(
                    orientation="h",
                    yanchor="bottom",
                    y=1.02,
                    xanchor="right",
                    x=1,
                ),
            )

            st.plotly_chart(
                prediction_chart,
                width="stretch",
                theme=None,
                config=PLOT_CONFIG,
            )

    with agenda_col:
        with st.container(border=True):
            st.markdown(
                '<p class="card-title">Agenda pasang surut</p>'
                '<p class="card-sub">Waktu terjadinya titik ekstrem prediksi</p>',
                unsafe_allow_html=True,
            )

            forecast_start = forecast["Waktu"].min().date()
            forecast_end = forecast["Waktu"].max().date()
            today = now.date()

            agenda_default = min(
                max(today, forecast_start),
                forecast_end,
            )

            agenda_date = st.date_input(
                "Pilih tanggal",
                value=agenda_default,
                min_value=forecast_start,
                max_value=forecast_end,
                key="prediction_agenda_date",
            )

            render_agenda(highs, lows, agenda_date)

    st.markdown("")

    with st.container(border=True):
        st.markdown(
            '<p class="card-title">Ringkasan harian</p>'
            '<p class="card-sub">Rekap prediksi ketinggian air per hari</p>',
            unsafe_allow_html=True,
        )

        st.dataframe(
            summary,
            width="stretch",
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
    st.markdown(
        "Jelajahi dan unduh data pengamatan pasang surut berdasarkan wilayah dan tanggal."
    )

    series, high_low = historical_data[selected_location]

    date_min = series["Date"].min().date()
    date_max = series["Date"].max().date()

    with st.container(border=True):
        st.markdown(
            '<p class="card-title">Filter data historis</p>'
            '<p class="card-sub">Tentukan periode pengamatan yang ingin ditampilkan</p>',
            unsafe_allow_html=True,
        )

        date_range = st.date_input(
            "Rentang tanggal",
            value=(date_min, date_max),
            min_value=date_min,
            max_value=date_max,
            key="explorer_date_range",
        )

    if isinstance(date_range, (tuple, list)) and len(date_range) == 2:
        start_date, end_date = date_range
    else:
        start_date = date_range
        end_date = date_range

    filtered = series[
        series["Date"].dt.date.between(start_date, end_date)
    ].copy()

    filtered_high_low = high_low.copy()

    # Filter tabel pasang-surut jika memiliki kolom tanggal yang dikenali.
    date_column = next(
        (
            column
            for column in filtered_high_low.columns
            if column.lower() in ["date", "datetime", "waktu", "tanggal"]
        ),
        None,
    )

    if date_column is not None:
        event_dates = pd.to_datetime(
            filtered_high_low[date_column],
            errors="coerce",
        )
        filtered_high_low = filtered_high_low[
            event_dates.dt.date.between(start_date, end_date)
        ]

    if start_date == end_date:
        st.caption(f"Menampilkan data tanggal {start_date:%d %B %Y}.")
    else:
        st.caption(
            f"Menampilkan data {start_date:%d %B %Y} "
            f"sampai {end_date:%d %B %Y}."
        )

    metric1, metric2, metric3 = st.columns(3)
    metric1.metric("Data series", f"{len(filtered):,} baris")
    metric2.metric("Data pasang-surut", f"{len(filtered_high_low):,} kejadian")
    metric3.metric("Wilayah", selected_location)

    data_tab, event_tab = st.tabs(
        ["?? Data Series", "?? Pasang & Surut"]
    )

    with data_tab:
        with st.container(border=True):
            st.markdown(
                '<p class="card-title">Data pengamatan muka air laut</p>'
                '<p class="card-sub">Data historis sesuai rentang tanggal terpilih</p>',
                unsafe_allow_html=True,
            )

            st.dataframe(
                filtered,
                width="stretch",
                hide_index=True,
            )

            st.download_button(
                "Unduh Data Series CSV",
                data=filtered.to_csv(index=False).encode("utf-8"),
                file_name=(
                    f"tidecast_series_{selected_location.lower()}_"
                    f"{start_date}_{end_date}.csv"
                ),
                mime="text/csv",
                key="download_series",
            )

    with event_tab:
        with st.container(border=True):
            st.markdown(
                '<p class="card-title">Data kejadian pasang dan surut</p>'
                '<p class="card-sub">Daftar titik ekstrem dari dataset historis</p>',
                unsafe_allow_html=True,
            )

            st.dataframe(
                filtered_high_low,
                width="stretch",
                hide_index=True,
            )

            st.download_button(
                "Unduh Data Pasang & Surut CSV",
                data=filtered_high_low.to_csv(index=False).encode("utf-8"),
                file_name=(
                    f"tidecast_pasangsuru_{selected_location.lower()}_"
                    f"{start_date}_{end_date}.csv"
                ),
                mime="text/csv",
                key="download_high_low",
            )



with tab_evaluation:
    st.markdown(
        "Analisis performa konfigurasi regresi harmonik pada setiap wilayah."
    )

    results = get_evaluation(selected_location)

    if results.empty:
        st.warning("Belum ada hasil evaluasi untuk wilayah ini.")
    else:
        best_idx = results["RMSE (m)"].idxmin()
        best_model = results.loc[best_idx]
        best_r2 = results["R2"].max()

        # Ringkasan performa model
        metric1, metric2, metric3, metric4 = st.columns(4)

        metric1.metric(
            "Konfigurasi model",
            f"{len(results)}",
        )
        metric2.metric(
            "Model terbaik",
            str(best_model["Model"]),
        )
        metric3.metric(
            "RMSE terendah",
            f"{best_model['RMSE (m)']:.4f} m",
        )
        metric4.metric(
            "R? tertinggi",
            f"{best_r2:.4f}",
        )

        st.markdown("")

        chart_col, table_col = st.columns([1, 1.25], gap="large")

        with chart_col:
            with st.container(border=True):
                st.markdown(
                    '<p class="card-title">Perbandingan RMSE</p>'
                    '<p class="card-sub">Semakin rendah RMSE, semakin kecil kesalahan prediksi</p>',
                    unsafe_allow_html=True,
                )

                metric_chart = px.bar(
                    results.sort_values("RMSE (m)", ascending=True),
                    x="Model",
                    y="RMSE (m)",
                    color_discrete_sequence=[CHART_COLORS["primary"]],
                    labels={"RMSE (m)": "RMSE (meter)"},
                )
                metric_chart.update_traces(
                    marker_line_width=0,
                    hovertemplate=(
                        "%{x}<br>RMSE: %{y:.4f} m<extra></extra>"
                    ),
                )
                metric_chart.update_layout(
                    showlegend=False,
                    bargap=0.45,
                )

                style_figure(
                    metric_chart,
                    height=370,
                    unified_hover=False,
                )
                st.plotly_chart(
                    metric_chart,
                    width="stretch",
                    theme=None,
                    config=PLOT_CONFIG,
                )

        with table_col:
            with st.container(border=True):
                st.markdown(
                    '<p class="card-title">Detail evaluasi model</p>'
                    '<p class="card-sub">Perbandingan seluruh metrik evaluasi</p>',
                    unsafe_allow_html=True,
                )

                st.dataframe(
                    results.style.format({
                        "MAE (m)": "{:.4f}",
                        "RMSE (m)": "{:.4f}",
                        "R2": "{:.4f}",
                    }),
                    width="stretch",
                    hide_index=True,
                )

                st.caption(
                    f"Model dengan RMSE terendah: {best_model['Model']}."
                )

        st.info(
            "Evaluasi menggunakan pembagian kronologis 80% data latih "
            "dan 20% data uji. Model produksi kemudian dilatih ulang "
            "menggunakan seluruh data."
        )



with tab_about:
    st.markdown(
        "Mengenal sistem, sumber data, dan pendekatan yang digunakan "
        "dalam TideCast AI."
    )

    st.markdown(
        """
        <div class="hero">
            <div class="hero-top">
                <div>
                    <h1>TideCast AI</h1>
                    <p>
                        Sistem prediksi pasang surut laut berbasis
                        regresi harmonik untuk wilayah Kepulauan Riau.
                    </p>
                </div>
                <div class="hero-badge">
                    Artificial Intelligence ? UMRAH
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("### Cakupan pemantauan")

    location_cols = st.columns(3)
    locations_about = [
        ("Batam", "Wilayah pemantauan pertama"),
        ("Tanjung Balai Karimun", "Wilayah pemantauan kedua"),
        ("Natuna", "Wilayah pemantauan ketiga"),
    ]

    for column, (name, description) in zip(
        location_cols, locations_about
    ):
        with column:
            with st.container(border=True):
                st.markdown(f"**{name}**")
                st.caption(description)

    st.markdown("### Sumber dan karakteristik data")

    data_col, method_col = st.columns(2, gap="large")

    with data_col:
        with st.container(border=True):
            st.markdown("**Sumber data**")
            st.markdown("Badan Meteorologi, Klimatologi, dan Geofisika (BMKG)")
            st.markdown("**Periode pengamatan**")
            st.markdown("30 September ? 30 November 2026")
            st.markdown("**Interval data**")
            st.markdown("10 menit")

    with method_col:
        with st.container(border=True):
            st.markdown("**Metode prediksi**")
            st.markdown("Regresi harmonik")
            st.markdown("**Komponen periodik**")
            st.markdown("Empat komponen sinusoidal dan kosinusoidal")
            st.markdown("**Algoritma estimasi**")
            st.markdown("Ridge Regression")

    st.markdown("### Metodologi dan evaluasi")

    st.markdown(
        """
        Model mempelajari pola periodik pasang surut melalui
        empat komponen sinusoidal dan kosinusoidal yang diestimasi
        menggunakan Ridge Regression.

        Kinerja model dievaluasi menggunakan tiga metrik:
        - **MAE:** rata-rata nilai absolut kesalahan prediksi.
        - **RMSE:** ukuran kesalahan prediksi yang memberi penalti
          lebih besar pada kesalahan yang tinggi.
        - **R?:** ukuran kemampuan model menjelaskan variasi data.
        """
    )

    st.info(
        "Evaluasi menggunakan pembagian kronologis 80% data latih "
        "dan 20% data uji. Model produksi dilatih ulang menggunakan "
        "seluruh data."
    )

    st.markdown("### Batasan sistem")

    st.warning(
        "Model menggunakan pendekatan periodik sederhana dan belum "
        "memasukkan seluruh faktor meteorologi maupun dinamika laut. "
        "Hasil prediksi, terutama untuk periode 30 hari, perlu "
        "ditafsirkan dengan memperhatikan keterbatasan tersebut."
    )

    st.divider()
    st.caption(
        "TideCast AI ? Artificial Intelligence Project ? Universitas Maritim Raja Ali Haji"
    )
