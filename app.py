from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.data_loader import DATA_DIRS, load_location_data
from src.comparison import load_comparison_data, polynomial_degree_comparison
from src.forecast_summary import find_tide_extremes
from src.predict import (
    FORECAST_OPTIONS,
    LOCATION_FILES,
    generate_forecast,
    load_model,
    now_wib,
)

ROOT = Path(__file__).resolve().parent
LOCATIONS = list(LOCATION_FILES)

PRIMARY = "#3B6FE0"
HIGH_COLOR = "#0E9AA7"
LOW_COLOR = "#E8833A"

MONTHS = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun",
          "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]
WEEKDAYS = ["Sen", "Sel", "Rab", "Kam", "Jum", "Sab", "Min"]

st.set_page_config(
    page_title="TideCast AI",
    page_icon="\U0001F30A",
    layout="wide",
    initial_sidebar_state="collapsed",
)


# --------------------------------------------------------------------------
# Helper
# --------------------------------------------------------------------------
def load_css() -> None:
    css_path = ROOT / "assets" / "css" / "style.css"
    if css_path.exists():
        st.markdown(
            f"<style>{css_path.read_text(encoding='utf-8')}</style>",
            unsafe_allow_html=True,
        )


def fmt_day(ts: pd.Timestamp) -> str:
    return f"{WEEKDAYS[ts.weekday()]}, {ts.day:02d} {MONTHS[ts.month - 1]} {ts.year}"


def fmt_short(ts: pd.Timestamp) -> str:
    return f"{ts.day:02d} {MONTHS[ts.month - 1]}, {ts:%H:%M}"


@st.cache_resource
def get_model(location: str) -> dict:
    return load_model(location)


@st.cache_data(ttl=600, max_entries=32)
def get_forecast(location: str, days: int, start_iso: str) -> pd.DataFrame:
    # start_iso ikut jadi kunci cache supaya hasil diperbarui tiap 10 menit.
    return generate_forecast(location, days, start=pd.Timestamp(start_iso))


@st.cache_data
def get_dataset(location: str):
    return load_location_data(location)


def style_figure(fig: go.Figure, height: int = 400) -> go.Figure:
    fig.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=8, r=8, t=16, b=8),
        hovermode="closest",
        showlegend=False,
        font=dict(size=13, color="#172033"),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
    )
    fig.update_xaxes(showgrid=False, automargin=True)
    fig.update_yaxes(gridcolor="#F0F2F6", zeroline=False, automargin=True)
    return fig


PLOT_CONFIG = {"displaylogo": False, "displayModeBar": "hover"}


# --------------------------------------------------------------------------
# Tab 1: Prediksi
# --------------------------------------------------------------------------
def render_prediction(location: str) -> None:
    horizon = st.radio(
        "Periode prediksi",
        list(FORECAST_OPTIONS),
        horizontal=True,
        key="horizon",
    )
    days = FORECAST_OPTIONS[horizon]

    try:
        artifact = get_model(location)
        start = now_wib()
        forecast = get_forecast(location, days, start.isoformat())
    except (FileNotFoundError, ValueError) as error:
        st.error(f"Prediksi untuk {location} tidak dapat ditampilkan.")
        st.caption(str(error))
        return

    events = find_tide_extremes(forecast)
    highs = events[events["Jenis"] == "Pasang"]
    lows = events[events["Jenis"] == "Surut"]

    # --- Ringkasan ---
    col_high, col_low, col_range = st.columns(3)

    for column, title, subset, card_key in (
        (col_high, "Pasang berikutnya", highs, "card_next_high"),
        (col_low, "Surut berikutnya", lows, "card_next_low"),
    ):
        with column, st.container(border=True, key=card_key):
            if subset.empty:
                st.metric(title, "-")
                st.caption("Tidak ada dalam periode ini")
            else:
                first = subset.iloc[0]
                st.metric(title, f"{first['Tinggi (m)']:.2f} m")
                st.caption(fmt_short(first["Waktu"]))

    values = forecast["Prediksi MSL (m)"]
    with col_range, st.container(border=True, key="card_range"):
        st.metric("Rentang ketinggian", f"{values.max() - values.min():.2f} m")
        st.caption(f"Terendah {values.min():.2f} m, tertinggi {values.max():.2f} m")

    # --- Grafik ---
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=forecast["Waktu"],
        y=values,
        mode="lines",
        line=dict(color=PRIMARY, width=2),
        hovertemplate="%{x|%d/%m/%Y %H:%M}<br>%{y:.3f} m<extra></extra>",
    ))
    for subset, name, color, symbol in (
        (highs, "Pasang", HIGH_COLOR, "triangle-up"),
        (lows, "Surut", LOW_COLOR, "triangle-down"),
    ):
        if not subset.empty:
            fig.add_trace(go.Scatter(
                x=subset["Waktu"],
                y=subset["Tinggi (m)"],
                mode="markers",
                marker=dict(color=color, size=10 if days <= 3 else 7, symbol=symbol),
                hovertemplate=(
                    f"{name}<br>%{{x|%d/%m/%Y %H:%M}}"
                    "<br>%{y:.3f} m<extra></extra>"
                ),
            ))
    fig.update_xaxes(tickformat="%H:%M" if days == 1 else "%d/%m")
    fig.update_yaxes(title_text="Ketinggian (m)")
    style_figure(fig, height=400)

    with st.container(border=True, key="card_chart"):
        st.markdown(
            '<p class="card-title">Grafik prediksi</p>'
            '<p class=card-sub>▲ pasang &nbsp;·&nbsp; ▼ surut &nbsp;·&nbsp; waktu WIB</p>',
            unsafe_allow_html=True,
        )
        st.plotly_chart(fig, width="stretch", theme=None, config=PLOT_CONFIG)

    # --- Jadwal ---
    with st.container(border=True, key="card_schedule"):
        st.markdown(
            '<p class="card-title">Jadwal pasang surut</p>'
            f'<p class="card-sub">{fmt_short(forecast["Waktu"].iloc[0])} sampai '
            f'{fmt_short(forecast["Waktu"].iloc[-1])} WIB</p>',
            unsafe_allow_html=True,
        )

        if events.empty:
            st.caption("Belum ada titik pasang/surut pada periode ini.")
        else:
            table = pd.DataFrame({
                "Tanggal": events["Waktu"].map(fmt_day),
                "Jam": events["Waktu"].dt.strftime("%H:%M"),
                "Kondisi": events["Jenis"],
                "Tinggi (m)": events["Tinggi (m)"].round(3),
            })
            # tinggi mengikuti jumlah baris (maks. 300 px) agar tidak ada baris kosong
            table_height = min(300, 38 + 35 * len(table))
            st.dataframe(table, width="stretch", hide_index=True, height=table_height)

        st.download_button(
            "Unduh prediksi (CSV)",
            data=forecast.to_csv(index=False).encode("utf-8"),
            file_name=f"tidecast_{location.lower()}_{days}_hari.csv",
            mime="text/csv",
        )

    # --- Informasi model dan evaluasi ---
    evaluation = artifact["evaluation"]

    st.markdown("**Informasi Model**")
    info1, info2, info3 = st.columns(3)
    info1.metric("Model", artifact["model_name"])
    info2.metric("Komponen", f"{len(artifact['periods'])}")
    info3.metric("Alpha Ridge", f"{artifact['alpha']:g}")

    st.caption(
        f"Model produksi dilatih menggunakan seluruh data "
        f"({artifact['training_rows']:,} baris), dari "
        f"{fmt_day(pd.Timestamp(artifact['trained_from']))} sampai "
        f"{fmt_day(pd.Timestamp(artifact['trained_until']))}. "
        f"Evaluasi menggunakan model yang dilatih sampai "
        f"{fmt_day(pd.Timestamp(evaluation['fit_end']))} "
        f"({evaluation['train_rows']:,} train + "
        f"{evaluation['validation_rows']:,} validation), "
        f"kemudian diuji pada {evaluation['test_rows']:,} data "
        f"({fmt_day(pd.Timestamp(evaluation['test_start']))} \u2013 {fmt_day(pd.Timestamp(evaluation['test_end']))})."
    )

    st.markdown("**Evaluasi pada Data Test**")
    metric1, metric2, metric3, metric4 = st.columns(4)
    metric1.metric("MAE", f"{evaluation['mae']:.4f} m")
    metric2.metric("RMSE", f"{evaluation['rmse']:.4f} m")
    metric3.metric("R\u00B2", f"{evaluation['r2']:.4f}")
    metric4.metric("NRMSE", f"{evaluation['nrmse']:.2f}%")

    st.caption(
        "Pembagian data kronologis: 70% train, 15% validation, "
        "dan 15% test. Pemilihan konfigurasi model dilakukan berdasarkan "
        "validation, sedangkan metrik di atas dihitung pada test. "
        "Prediksi hanya memakai pola periodik waktu, tanpa faktor cuaca, "
        "sehingga hasilnya merupakan estimasi."
    )


# --------------------------------------------------------------------------
# Tab 2: Dataset
# --------------------------------------------------------------------------
def render_dataset(location: str) -> None:
    try:
        series, high_low = get_dataset(location)
    except (FileNotFoundError, ValueError) as error:
        st.error(f"Dataset {location} belum bisa dimuat.")
        st.caption(str(error))
        st.markdown(
            "Letakkan folder `batam`, `karimun`, dan `natuna` (berisi file CSV BMKG) "
            f"di dalam `{DATA_DIRS[0]}`."
        )
        return

    date_min = series["Date"].min().date()
    date_max = series["Date"].max().date()

    date_range = st.date_input(
        "Rentang tanggal",
        value=(date_min, date_max),
        min_value=date_min,
        max_value=date_max,
        key="dataset_date_range",
    )

    # Saat user baru memilih tanggal awal, Streamlit mengembalikan tuple 1 elemen.
    if not isinstance(date_range, (tuple, list)):
        date_range = (date_range,)
    if len(date_range) < 2:
        st.info("Pilih tanggal akhir untuk melengkapi rentang.")
        return
    start_date, end_date = date_range

    filtered = series[series["Date"].dt.date.between(start_date, end_date)]
    filtered_hl = high_low[high_low["Waktu"].dt.date.between(start_date, end_date)]

    m1, m2, m3 = st.columns(3)
    m1.metric("Baris pengamatan", f"{len(filtered):,}")
    m2.metric("Kejadian pasang/surut", f"{len(filtered_hl):,}")
    m3.metric("Interval", "10 menit")
    st.caption(
        f"Sumber: BMKG \u00B7 {location} \u00B7 data tersedia "
        f"{fmt_day(pd.Timestamp(date_min))} sampai {fmt_day(pd.Timestamp(date_max))}. "
        "Model dilatih dari kolom MSL."
    )

    view = st.radio(
        "Tampilkan",
        ["Data pengamatan", "Pasang & surut"],
        horizontal=True,
        key="dataset_view",
    )

    if filtered.empty:
        st.warning("Tidak ada data pada rentang tanggal ini.")
        return

    if view == "Data pengamatan":
        plot_df = filtered.set_index("Date")["MSL"]
        if len(plot_df) > 1500:  # ringankan grafik untuk rentang panjang
            plot_df = plot_df.resample("1h").mean().dropna()

        fig = go.Figure(go.Scatter(
            x=plot_df.index,
            y=plot_df.values,
            mode="lines",
            line=dict(color=PRIMARY, width=1.6),
            hovertemplate="%{x|%d/%m/%Y %H:%M}<br>%{y:.3f} m<extra></extra>",
        ))
        fig.update_xaxes(tickformat="%d/%m")
        fig.update_yaxes(title_text="MSL (m)")
        style_figure(fig, height=300)
        st.plotly_chart(fig, width="stretch", theme=None, config=PLOT_CONFIG)

        table, file_part = filtered, "series"
    else:
        table, file_part = filtered_hl, "pasang_surut"
        if table.empty:
            st.warning("Tidak ada kejadian pasang/surut pada rentang ini.")
            return

    st.dataframe(table, width="stretch", hide_index=True, height=360)
    st.download_button(
        "Unduh CSV",
        data=table.to_csv(index=False).encode("utf-8"),
        file_name=f"tidecast_{file_part}_{location.lower()}_{start_date}_{end_date}.csv",
        mime="text/csv",
        key="dataset_download",
    )


# --------------------------------------------------------------------------

# --------------------------------------------------------------------------
# Perbandingan Model
# --------------------------------------------------------------------------
def render_comparison(location: str) -> None:
    st.subheader("Evaluasi Perbandingan Model")
    st.caption(
        "Seluruh model menggunakan pembagian data kronologis "
        "70% train, 15% validation, dan 15% test."
    )

    try:
        metrics, predictions, train_validation, test, metadata = (
            load_comparison_data(location)
        )
    except Exception as exc:
        st.error(f"Gagal memuat perbandingan model: {exc}")
        return

    st.markdown("**Ringkasan pembagian data**")
    c1, c2, c3 = st.columns(3)
    c1.metric("Train", f"{metadata['train_rows']:,} baris")
    c2.metric("Validation", f"{metadata['validation_rows']:,} baris")
    c3.metric("Test", f"{metadata['test_rows']:,} baris")

    st.caption(
        f"Data train: {fmt_day(pd.Timestamp(metadata['train_start']))} "
        f"sampai {fmt_day(pd.Timestamp(metadata['train_end']))}. "
        f"Pengujian: {fmt_day(pd.Timestamp(metadata['test_start']))} "
        f"sampai {fmt_day(pd.Timestamp(metadata['test_end']))}."
    )

    st.markdown("**Tabel metrik pada data test**")
    display_metrics = metrics.drop(
        columns=["Validation RMSE (m)"],
        errors="ignore",
    ).copy()
    for column in ["MAE (m)", "RMSE (m)", "R2", "NRMSE (%)"]:
        display_metrics[column] = display_metrics[column].round(4)

    st.dataframe(
        display_metrics,
        width="stretch",
        hide_index=True,
    )

    polynomial_rows = metrics[
        metrics["Kelompok Model"].str.startswith("Polynomial Regression")
    ]
    if polynomial_rows.empty:
        st.warning("Model Polynomial tidak ditemukan.")
        return

    best_polynomial_family = polynomial_rows.loc[
        polynomial_rows["Validation RMSE (m)"].idxmin(),
        "Kelompok Model",
    ]

    required_columns = [
        "Aktual",
        "Linear Regression",
        best_polynomial_family,
        "11 Komponen",
    ]
    missing_columns = [
        column for column in required_columns
        if column not in predictions.columns
    ]
    if missing_columns:
        st.error(f"Kolom prediksi belum tersedia: {missing_columns}")
        return

    st.markdown("**Grafik aktual vs prediksi**")
    degree = st.slider(
        "Polynomial Degree",
        min_value=1,
        max_value=10,
        value=3,
        step=1,
        help="Eksplorasi pengaruh derajat Polynomial pada data test. Jangan gunakan hasil test untuk memilih model atau tuning hyperparameter; evaluasi test final harus dilakukan setelah model ditetapkan.",
        key=f"comparison_degree_{location}",
    )

    try:
        degree_predictions, degree_metrics = polynomial_degree_comparison(
            train_validation,
            test,
            degree,
        )
    except Exception as exc:
        st.error(f"Gagal menghitung Polynomial Degree {degree}: {exc}")
        return

    metric_cols = st.columns(3)
    metric_cols[0].metric("Polynomial MAE", f"{degree_metrics['mae']:.4f} m")
    metric_cols[1].metric("Polynomial RMSE", f"{degree_metrics['rmse']:.4f} m")
    metric_cols[2].metric("Polynomial R\u00B2", f"{degree_metrics['r2']:.4f}")

    chart_rows = min(len(predictions), 432)
    chart_data = predictions.iloc[:chart_rows]

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=chart_data["Date"],
        y=chart_data["Aktual"],
        name="Aktual",
        mode="lines",
        line=dict(color="#172033", width=2),
    ))
    fig.add_trace(go.Scatter(
        x=chart_data["Date"],
        y=chart_data["Linear Regression"],
        name="Linear Regression",
        mode="lines",
        line=dict(color="#E8833A", width=1.5),
    ))
    fig.add_trace(go.Scatter(
        x=chart_data["Date"],
        y=chart_data[best_polynomial_family],
        name=f"Polynomial terbaik ({best_polynomial_family})",
        mode="lines",
        line=dict(color="#8E63CE", width=1.5),
    ))
    fig.add_trace(go.Scatter(
        x=chart_data["Date"],
        y=chart_data["11 Komponen"],
        name="Harmonik 11 Komponen",
        mode="lines",
        line=dict(color="#0E9AA7", width=1.7),
    ))
    fig.add_trace(go.Scatter(
        x=chart_data["Date"],
        y=degree_predictions[:chart_rows],
        name=f"Polynomial Degree {degree}",
        mode="lines",
        line=dict(color="#D1495B", width=1.5, dash="dash"),
    ))

    fig.update_layout(
        showlegend=True,
        legend=dict(orientation="h", y=-0.25),
    )
    fig.update_xaxes(title_text="Waktu", tickformat="%d/%m %H:%M")
    fig.update_yaxes(title_text="Ketinggian MSL (m)")
    style_figure(fig, height=470)
    fig.update_layout(showlegend=True, legend=dict(orientation="h", y=-0.25))
    st.plotly_chart(fig, width="stretch", theme=None, config=PLOT_CONFIG)

    st.caption(
        f"Grafik menampilkan {chart_rows} titik pertama dari data test "
        f"untuk memudahkan pembacaan. Polynomial terbaik berdasarkan "
        f"validation adalah {best_polynomial_family}. "
        "Metrik slider dihitung pada seluruh data test."
    )

    st.markdown("**Interpretasi otomatis**")

    best_row = metrics.iloc[0]
    linear_row = metrics.loc[
        metrics["Kelompok Model"] == "Linear Regression"
    ].iloc[0]
    polynomial_row = metrics.loc[
        metrics["Kelompok Model"] == best_polynomial_family
    ].iloc[0]

    linear_status = (
        "belum mengungguli baseline prediksi rata-rata"
        if linear_row["R2"] <= 0
        else "sudah mengungguli baseline prediksi rata-rata"
    )
    polynomial_status = (
        "belum mengungguli baseline prediksi rata-rata"
        if polynomial_row["R2"] <= 0
        else "sudah mengungguli baseline prediksi rata-rata"
    )

    st.markdown(
        f"- Model dengan RMSE test terendah adalah "
        f"**{best_row['Kelompok Model']}**, dengan MAE "
        f"{best_row['MAE (m)']:.4f} m, RMSE "
        f"{best_row['RMSE (m)']:.4f} m, dan R² "
        f"{best_row['R2']:.4f}."
    )
    st.markdown(
        f"- **Linear Regression** memiliki R² "
        f"{linear_row['R2']:.4f}, sehingga {linear_status} "
        f"pada data test."
    )
    st.markdown(
        f"- **{best_polynomial_family}** memiliki R² "
        f"{polynomial_row['R2']:.4f}, sehingga {polynomial_status} "
        f"pada data test. Keluarga Polynomial terbaik dipilih "
        f"berdasarkan Validation RMSE."
    )
    st.markdown(
        "- Linear Regression dan Polynomial hanya menangkap tren, sedangkan "
        "pasang surut berosilasi periodik (sekitar 12,4 jam dan 24 jam), "
        "sehingga keduanya sulit mengikuti pola gelombangnya.\n"
        "- Model Harmonik memakai fitur sin/cos dengan periode konstituen "
        "pasang surut, sehingga mampu mengikuti pola periodik tersebut.\n"
        "- Pada slider, derajat polinomial yang tinggi cenderung overfit dan "
        "tidak stabil saat diekstrapolasi ke data test."
    )

    st.caption(
        "Interpretasi ini mengikuti metrik pada lokasi terpilih. "
        "Hasil slider Polynomial Degree merupakan eksplorasi pada data "
        "test, bukan dasar pemilihan model final."
    )
# Halaman
# --------------------------------------------------------------------------
load_css()

st.markdown(
    '<div class="app-title">\U0001F30A TideCast AI</div>'
    '<div class="app-sub">Prediksi pasang surut laut di Kepulauan Riau</div>',
    unsafe_allow_html=True,
)

selected_location = st.radio(
    "Lokasi",
    LOCATIONS,
    horizontal=True,
    key="location",
)

tab_prediction, tab_dataset, tab_comparison = st.tabs(
    ["Prediksi", "Dataset", "Perbandingan Model"]
)

with tab_prediction:
    render_prediction(selected_location)

with tab_dataset:
    render_dataset(selected_location)

with tab_comparison:
    render_comparison(selected_location)






