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
NAV_ITEMS = ["Prediksi", "Dataset", "Perbandingan Model"]

PRIMARY = "#2563C8"
HIGH_COLOR = "#1D4FA8"
LOW_COLOR = "#1F2A44"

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


def toggle_menu() -> None:
    """Buka/tutup drawer menu (hanya terlihat di layar kecil)."""
    st.session_state["menu_open"] = not st.session_state.get("menu_open", False)


def close_menu() -> None:
    st.session_state["menu_open"] = False


def style_figure(fig: go.Figure, height: int = 400) -> go.Figure:
    fig.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=8, r=8, t=16, b=8),
        hovermode="closest",
        showlegend=False,
        font=dict(family="Roboto, Segoe UI, sans-serif", size=13, color="#3B4358"),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        hoverlabel=dict(bgcolor="#1F2A44", font=dict(color="#FFFFFF")),
    )
    fig.update_xaxes(showgrid=False, automargin=True, linecolor="#E8ECF4")
    fig.update_yaxes(gridcolor="#EEF1F7", zeroline=False, automargin=True)
    return fig


PLOT_CONFIG = {"displaylogo": False, "displayModeBar": "hover"}


# --------------------------------------------------------------------------
# Elemen tampilan (HTML)
# --------------------------------------------------------------------------
ICON_WAVE = (
    '<path d="M2 9c2.5-3 5-3 7.5 0s5 3 7.5 0 3-2 5-1"/>'
    '<path d="M2 16c2.5-3 5-3 7.5 0s5 3 7.5 0 3-2 5-1"/>'
)
ICON_DB = (
    '<ellipse cx="12" cy="5" rx="8" ry="3"/>'
    '<path d="M4 5v14c0 1.7 3.6 3 8 3s8-1.3 8-3V5"/>'
    '<path d="M4 12c0 1.7 3.6 3 8 3s8-1.3 8-3"/>'
)
ICON_BARS = '<path d="M5 21V11M12 21V3M19 21V8"/>'
# Pasang / surut: panah di atas garis gelombang (muka air naik / turun)
ICON_WATER = '<path d="M3 19c1.5-1.4 3-1.4 4.5 0s3 1.4 4.5 0 3-1.4 4.5 0 3 1.4 4.5 0"/>'
ICON_HIGH = ICON_WATER + '<path d="M12 13V4M8.5 7.5 12 4l3.5 3.5"/>'
ICON_LOW = ICON_WATER + '<path d="M12 4v9M8.5 9.5 12 13l3.5-3.5"/>'
ICON_DOC = '<rect x="5" y="3" width="14" height="18" rx="3"/><path d="M9 8h6M9 12h6M9 16h3"/>'
ICON_CLOCK = '<circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/>'
PAGE_ICONS = {
    "Prediksi": ICON_WAVE,
    "Dataset": ICON_DB,
    "Perbandingan Model": ICON_BARS,
}


def svg(path: str, size: int = 20, stroke: float = 2) -> str:
    return (
        f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" '
        f'stroke="currentColor" stroke-width="{stroke}" stroke-linecap="round" '
        f'stroke-linejoin="round" aria-hidden="true">{path}</svg>'
    )


def section(title: str, right: str = "") -> None:
    extra = f"<em>{right}</em>" if right else ""
    st.markdown(
        f'<div class="sec"><span>{title}</span>{extra}</div>',
        unsafe_allow_html=True,
    )


def fmt_delta(minutes: int) -> str:
    if minutes < 1:
        return "sekarang"
    if minutes < 60:
        return f"dalam {minutes} mnt"
    if minutes < 1440:
        return f"dalam {minutes // 60} j {minutes % 60} mnt"
    return f"dalam {minutes // 1440} hr {(minutes % 1440) // 60} j"


def try_model(location: str) -> dict | None:
    try:
        return get_model(location)
    except Exception:  # elemen dekoratif tidak boleh menjatuhkan halaman
        return None


def topbar_html(location: str, menu_open: bool = False) -> str:
    now = now_wib()
    state = " menu-open" if menu_open else ""
    return (
        f'<div class="topbar{state}">'
        f'<div class="brand">{svg(ICON_WAVE, 30, 2.2)}<span>TideCast AI</span></div>'
        f'<div class="status-pill">{svg(ICON_CLOCK, 18)}'
        f'<b>{location}</b><span>{fmt_day(now)}, {now:%H:%M} WIB</span></div>'
        '<div class="who"><span>Kepulauan Riau</span>'
        f'<span class="avatar">{location[:1]}</span></div>'
        '</div>'
    )


def page_head_html(page: str) -> str:
    return (
        '<div class="page-head">'
        f'<div class="page-title">{page}</div>'
        f'<div class="page-icon">{svg(PAGE_ICONS[page], 20)}</div>'
        '</div>'
    )


def sidebar_details_html(artifact: dict | None) -> str:
    if artifact is None:
        return ""
    ev = artifact["evaluation"]
    r2 = float(ev["r2"])
    total = ev["train_rows"] + ev["validation_rows"] + ev["test_rows"]
    fit_share = (ev["train_rows"] + ev["validation_rows"]) / total if total else 0
    r2_width = max(0.0, min(r2, 1.0)) * 100
    return (
        '<div class="side-details">'
        '<div class="side-title">Detail model</div>'
        f'<div class="meter"><div class="meter-head">{svg(ICON_WAVE, 20)}<span>Akurasi</span></div>'
        f'<div class="bar"><i style="width:{r2_width:.1f}%"></i></div>'
        f'<small>R² {r2:.4f} dari 1</small></div>'
        f'<div class="meter"><div class="meter-head">{svg(ICON_DB, 20)}<span>Data latih</span></div>'
        f'<div class="bar"><i style="width:{fit_share * 100:.1f}%"></i></div>'
        f'<small>{artifact["training_rows"]:,} baris, {fit_share * 100:.0f}% untuk latih dan validasi</small></div>'
        '<div class="side-foot">Sumber data: BMKG</div>'
        '</div>'
    )


def model_card_html(artifact: dict | None, location: str) -> str:
    if artifact is None:
        return ""
    return (
        '<div class="doc-card">'
        f'<div class="doc-top">{svg(ICON_DOC, 18)}'
        f'<div class="doc-title">Model {artifact["model_name"]}<br>{location}</div></div>'
        f'<span class="doc-dot">{location[:1]}</span>'
        '<div class="doc-meta"><small>Terakhir dilatih</small>'
        f'<span>{fmt_short(pd.Timestamp(artifact["trained_until"]))}</span></div>'
        '</div>'
    )


def schedule_table_html(events: pd.DataFrame, origin: pd.Timestamp) -> str:
    rows = []
    for i, (ts, kind, height) in enumerate(
        zip(events["Waktu"], events["Jenis"], events["Tinggi (m)"])
    ):
        is_high = kind == "Pasang"
        minutes = int((ts - origin).total_seconds() // 60)
        rows.append(
            f'<tr class="{"is-next" if i == 0 else ""}">'
            f'<td><div class="kind"><span class="chip {"high" if is_high else "low"}">'
            f'{svg(ICON_HIGH if is_high else ICON_LOW, 18, 2)}</span>{kind}</div></td>'
            f'<td>{fmt_day(ts)}</td>'
            f'<td>{ts:%H:%M}</td>'
            f'<td class="num">{height:.3f} m</td>'
            f'<td class="dim">{fmt_delta(minutes)}</td>'
            '</tr>'
        )
    # satu baris tanpa newline/indentasi supaya tidak dibaca sebagai blok kode markdown
    return (
        '<div class="files-wrap"><table class="files"><thead><tr>'
        '<th>Kondisi</th><th>Tanggal</th><th>Jam (WIB)</th>'
        '<th class="num">Tinggi</th><th>Waktu</th>'
        '</tr></thead><tbody>' + "".join(rows) + '</tbody></table></div>'
    )


def build_tide_figure(
    forecast: pd.DataFrame,
    highs: pd.DataFrame,
    lows: pd.DataFrame,
    days: int,
    compact: bool = False,
) -> go.Figure:
    """Grafik prediksi. compact=True: versi ponsel (pendek, tanpa judul sumbu)."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=forecast["Waktu"],
        y=forecast["Prediksi MSL (m)"],
        mode="lines",
        line=dict(color=PRIMARY, width=2.2 if compact else 2.4),
        hovertemplate="%{x|%d/%m/%Y %H:%M}<br>%{y:.3f} m<extra></extra>",
    ))
    for subset, name, color, symbol in (
        (highs, "Pasang", HIGH_COLOR, "triangle-up"),
        (lows, "Surut", LOW_COLOR, "triangle-down"),
    ):
        if not subset.empty:
            if compact:
                size = 8 if days <= 3 else 6
            else:
                size = 10 if days <= 3 else 7
            fig.add_trace(go.Scatter(
                x=subset["Waktu"],
                y=subset["Tinggi (m)"],
                mode="markers",
                marker=dict(
                    color=color,
                    size=size,
                    symbol=symbol,
                    line=dict(color="#FFFFFF", width=1.5),
                ),
                hovertemplate=(
                    f"{name}<br>%{{x|%d/%m/%Y %H:%M}}"
                    "<br>%{y:.3f} m<extra></extra>"
                ),
            ))
    fig.update_xaxes(tickformat="%H:%M" if days == 1 else "%d/%m")

    if not compact:
        fig.update_yaxes(title_text="Ketinggian (m)")
        return style_figure(fig, height=400)

    # ponsel: pendek, margin rapat, satuan meter di label sumbu (bukan judul
    # sumbu yang memakan lebar), dan tanpa drag supaya halaman tetap mudah di-scroll.
    style_figure(fig, height=240)
    fig.update_layout(margin=dict(l=4, r=10, t=8, b=4), dragmode=False)
    fig.update_xaxes(tickfont=dict(size=11), fixedrange=True)
    fig.update_yaxes(ticksuffix=" m", tickfont=dict(size=11), fixedrange=True)
    return fig


# --------------------------------------------------------------------------
# Halaman 1: Prediksi
# --------------------------------------------------------------------------
def render_prediction(location: str, horizon: str) -> None:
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
    section("Ringkasan", f"periode {horizon.lower()}")
    col_high, col_low, col_range = st.columns(3)

    for column, title, subset, tile_key in (
        (col_high, "Pasang berikutnya", highs, "tile_next_high"),
        (col_low, "Surut berikutnya", lows, "tile_next_low"),
    ):
        with column, st.container(border=True, key=tile_key):
            if subset.empty:
                st.metric(title, "-")
                st.caption("Tidak ada dalam periode ini")
            else:
                first = subset.iloc[0]
                st.metric(title, f"{first['Tinggi (m)']:.2f} m")
                st.caption(fmt_short(first["Waktu"]))

    values = forecast["Prediksi MSL (m)"]
    with col_range, st.container(border=True, key="tile_range"):
        st.metric("Rentang ketinggian", f"{values.max() - values.min():.2f} m")
        st.caption(f"Terendah {values.min():.2f} m, tertinggi {values.max():.2f} m")

    # --- Grafik ---
    # Dua versi grafik dirender; CSS (style.css) memilih mana yang tampil menurut
    # lebar layar: versi desktop (tinggi 400) atau versi ponsel yang lebih pendek.
    section("Grafik prediksi", "▲ pasang &nbsp; ▼ surut &nbsp; waktu WIB")
    with st.container(border=True, key="card_chart_desktop"):
        st.plotly_chart(
            build_tide_figure(forecast, highs, lows, days),
            width="stretch", theme=None, config=PLOT_CONFIG,
        )
    with st.container(border=True, key="card_chart_mobile"):
        st.plotly_chart(
            build_tide_figure(forecast, highs, lows, days, compact=True),
            width="stretch", theme=None,
            config={**PLOT_CONFIG, "displayModeBar": False},
        )

    # --- Jadwal ---
    section(
        "Jadwal pasang surut",
        f'{fmt_short(forecast["Waktu"].iloc[0])} sampai '
        f'{fmt_short(forecast["Waktu"].iloc[-1])} WIB',
    )
    if events.empty:
        st.caption("Belum ada titik pasang/surut pada periode ini.")
    else:
        st.markdown(
            schedule_table_html(events, forecast["Waktu"].iloc[0]),
            unsafe_allow_html=True,
        )

    st.download_button(
        "Unduh prediksi (CSV)",
        data=forecast.to_csv(index=False).encode("utf-8"),
        file_name=f"tidecast_{location.lower()}_{days}_hari.csv",
        mime="text/csv",
    )

    # --- Informasi model dan evaluasi ---
    evaluation = artifact["evaluation"]

    section("Informasi model")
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

    section("Evaluasi pada data test")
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
# Halaman 2: Dataset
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

    section(f"Dataset {location}")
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
            line=dict(color=PRIMARY, width=1.8),
            hovertemplate="%{x|%d/%m/%Y %H:%M}<br>%{y:.3f} m<extra></extra>",
        ))
        fig.update_xaxes(tickformat="%d/%m")
        fig.update_yaxes(title_text="MSL (m)")
        style_figure(fig, height=300)
        with st.container(border=True, key="card_chart"):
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
# Halaman 3: Perbandingan Model
# --------------------------------------------------------------------------
def render_comparison(location: str) -> None:
    section("Evaluasi perbandingan model")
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

    section("Ringkasan pembagian data")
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

    section("Tabel metrik pada data test")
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

    section("Grafik aktual vs prediksi")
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
        line=dict(color="#1F2A44", width=2),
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

    fig.update_xaxes(title_text="Waktu", tickformat="%d/%m %H:%M")
    fig.update_yaxes(title_text="Ketinggian MSL (m)")
    style_figure(fig, height=470)
    fig.update_layout(showlegend=True, legend=dict(orientation="h", y=-0.25))
    with st.container(border=True, key="card_chart"):
        st.plotly_chart(fig, width="stretch", theme=None, config=PLOT_CONFIG)

    st.caption(
        f"Grafik menampilkan {chart_rows} titik pertama dari data test "
        f"untuk memudahkan pembacaan. Polynomial terbaik berdasarkan "
        f"validation adalah {best_polynomial_family}. "
        "Metrik slider dihitung pada seluruh data test."
    )

    section("Interpretasi otomatis")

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


# --------------------------------------------------------------------------
# Halaman utama
# --------------------------------------------------------------------------
load_css()

# Nilai widget dibaca dari session_state karena sidebar & top bar digambar
# sebelum widget lokasi di kolom konten.
location = st.session_state.get("location", LOCATIONS[0])
if location not in LOCATIONS:
    location = LOCATIONS[0]
artifact_now = try_model(location)

menu_open = st.session_state.get("menu_open", False)
st.markdown(topbar_html(location, menu_open), unsafe_allow_html=True)

# Tombol hamburger + scrim untuk drawer menu. Di desktop keduanya disembunyikan CSS.
with st.container(key="menu_toggle"):
    st.button("Menu", key="menu_btn", on_click=toggle_menu)
if menu_open:
    with st.container(key="menu_scrim"):
        st.button("Tutup menu", key="menu_scrim_btn", on_click=close_menu)

side_col, main_col = st.columns([1, 3.6], gap="small")

# --- Sidebar biru ---
with side_col, st.container(key="sidebar"):
    if st.button(
        "Perbarui prediksi", key="refresh", width="stretch", on_click=close_menu
    ):
        get_forecast.clear()  # paksa hitung ulang dari waktu sekarang
    page = st.radio(
        "Navigasi",
        NAV_ITEMS,
        key="nav",
        label_visibility="collapsed",
        on_change=close_menu,
    )
    st.markdown(sidebar_details_html(artifact_now), unsafe_allow_html=True)

# --- Konten ---
with main_col, st.container(key="content"):
    head_left, head_right = st.columns([1, 1], vertical_alignment="center")
    head_left.markdown(page_head_html(page), unsafe_allow_html=True)

    horizon = list(FORECAST_OPTIONS)[0]
    if page == "Prediksi":
        with head_right:
            horizon = st.radio(
                "Periode prediksi",
                list(FORECAST_OPTIONS),
                horizontal=True,
                key="horizon",
                label_visibility="collapsed",
            )

    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

    section("Lokasi stasiun")
    cards_col, model_col = st.columns([3, 1])
    with cards_col:
        st.radio(
            "Lokasi",
            LOCATIONS,
            horizontal=True,
            key="location",
            label_visibility="collapsed",
        )
    with model_col:
        st.markdown(model_card_html(artifact_now, location), unsafe_allow_html=True)

    if page == "Prediksi":
        render_prediction(location, horizon)
    elif page == "Dataset":
        render_dataset(location)
    else:
        render_comparison(location)
