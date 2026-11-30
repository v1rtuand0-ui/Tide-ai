# Folder dataset

Letakkan folder dataset BMKG di sini, sehingga strukturnya menjadi:

    data/
    ├── batam/
    │   ├── (Batam) chart_data.csv
    │   └── (Batam) pasang_surut.csv
    ├── karimun/
    │   ├── (Tj. Balai karimun) chart_data.csv
    │   └── (Tj. Balai karimun) pasang_surut.csv
    └── natuna/
        ├── (natuna) chart_data.csv
        └── (natuna) pasang_surut.csv

Kolom yang diharapkan:
- chart_data.csv     : Date, EST, MSL, LAT
- pasang_surut.csv   : Waktu, Ketinggian (m), Jenis

Tab **Prediksi** tetap jalan tanpa folder ini (hanya butuh folder `models/`);
tab **Dataset** dan `python -m src.train` membutuhkannya.
