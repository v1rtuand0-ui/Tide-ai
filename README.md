# TideCast AI

Aplikasi prediksi pasang surut berbasis data BMKG untuk Batam, Tanjung Balai Karimun, dan Natuna.

## Model

Model Harmonik menggunakan 11 komponen pasang surut dan Ridge Regression.

## Instalasi

```bash
pip install -r requirements.txt
```

## Menjalankan aplikasi

```bash
streamlit run app.py
```

## Pelatihan model

```bash
python -m src.train
```

## Perbandingan model

```bash
python -m src.compare
```

## Struktur proyek

- app.py: Dashboard Streamlit.
- data/: Dataset BMKG.
- models/: Model produksi Joblib.
- reports/: Laporan evaluasi.
- src/: Modul pemrosesan, pelatihan, dan evaluasi.

## Catatan

Prediksi merupakan estimasi berdasarkan pola periodik pasang surut dan tidak memasukkan faktor cuaca secara langsung.
