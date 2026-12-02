# TideCast AI

Aplikasi prediksi pasang surut berbasis data BMKG untuk **Batam**, **Tanjung Balai Karimun**, dan **Natuna**.

Model yang dipakai adalah **Model Harmonik**: 11 komponen gelombang pasang surut (sinus dan kosinus) yang dicocokkan ke data dengan **Ridge Regression**. Model ini hanya memakai pola periodik waktu, tanpa data cuaca.

---

## Daftar isi

1. [Instalasi dan cara menjalankan](#instalasi-dan-cara-menjalankan)
2. [Cara membaca angka: apa arti "pasang 0,xx m" dan "surut -0,xx m"](#cara-membaca-angka)
3. [Kenapa "Rentang ketinggian" bisa mendekati 3 m](#kenapa-rentang-ketinggian-bisa-mendekati-3-m)
4. [Glosarium istilah](#glosarium-istilah)
5. [Cara kerja model](#cara-kerja-model)
6. [Evaluasi dan metrik](#evaluasi-dan-metrik)
7. [Struktur proyek](#struktur-proyek)
8. [Keterbatasan](#keterbatasan)

---

## Instalasi dan cara menjalankan

```bash
pip install -r requirements.txt
```

Menjalankan aplikasi:

```bash
streamlit run app.py
```

Pelatihan ulang model produksi (membaca folder `data/`, menyimpan ke `models/`):

```bash
python -m src.train
```

Perbandingan model (Dummy, Linear, Polynomial, Harmonik), hasilnya ke `reports/comparison/`:

```bash
python -m src.compare
```

Evaluasi tambahan (opsional):

```bash
python -m src.evaluate_splits        # metrik per pembagian train / validation / test
python -m src.walk_forward           # uji walk-forward + akurasi waktu pasang/surut
python -m src.horizon_backtest       # uji akurasi menurut panjang prediksi (1/3/7/30 hari)
python -m src.plot_horizon_backtest  # grafik HTML dari hasil horizon backtest
```

> Versi `scikit-learn` harus sama dengan yang tertulis di `requirements.txt` (`1.9.1`) karena file model `.joblib` disimpan dengan versi itu.

---

## Cara membaca angka

### Semua ketinggian dihitung terhadap MSL, bukan terhadap dasar laut

Angka ketinggian di aplikasi (kolom **Tinggi (m)**, **Prediksi MSL (m)**, dan sumbu Y grafik) adalah **selisih tinggi muka air terhadap MSL (Mean Sea Level, rata-rata muka laut)**.

- **Nilai positif** → muka air **di atas** rata-rata muka laut.
- **Nilai negatif** → muka air **di bawah** rata-rata muka laut.
- **Nilai 0** → muka air tepat di rata-rata muka laut.

Angka ini **bukan kedalaman air** dan **bukan tinggi gelombang**. Dermaga atau pelabuhan yang kedalamannya 5 m tidak otomatis jadi 5,82 m saat "pasang 0,82 m". Kedalaman sebenarnya = kedalaman acuan peta + selisih tinggi di atas acuan tersebut (lihat bagian [LAT](#tiga-kolom-di-dataset-msl-est-dan-lat)).

### Contoh pembacaan

Misalkan tabel jadwal menampilkan:

| Kondisi | Tinggi |
|---|---|
| Pasang | 0.820 m |
| Surut | -1.070 m |

Artinya:

- **Pasang 0,82 m** → pada jam itu muka air berada **0,82 m di atas** rata-rata muka laut (puncak lokal naik-turunnya air).
- **Surut -1,07 m** → pada jam itu muka air berada **1,07 m di bawah** rata-rata muka laut (lembah lokal).
- Selisih keduanya, **0,82 − (−1,07) = 1,89 m**, adalah seberapa jauh air naik atau turun di antara kedua titik itu.

Karena MSL adalah *rata-rata*, wajar kalau nilai surut lebih sering negatif dan nilai pasang lebih sering positif. Tapi ini **bukan aturan mutlak**, lihat berikut.

### Kenapa ada "Pasang" bernilai negatif atau "Surut" bernilai positif?

Aplikasi menandai **Pasang** untuk setiap *puncak lokal* kurva dan **Surut** untuk setiap *lembah lokal* (fungsi `find_peaks`, lihat `src/forecast_summary.py`; riak lebih kecil dari 0,02 m diabaikan). Jadi label ini berarti "titik tertinggi / terendah di sekitarnya", bukan "di atas / di bawah nol".

Pada hari tertentu, terutama saat pasang perbani (lihat glosarium) atau di Natuna yang pola pasang surutnya campuran condong harian tunggal, puncak yang satu bisa hanya setinggi −0,16 m atau lembah yang satu masih di +0,52 m. Contoh nyata dari data BMKG di repo ini:

| Lokasi | Pasang terendah di data | Surut tertinggi di data |
|---|---|---|
| Batam | +0,35 m | +0,23 m |
| Karimun | **−0,16 m** | −0,18 m |
| Natuna | +0,01 m | **+0,52 m** |

### Tiga kolom di dataset: MSL, EST, dan LAT

File `chart_data.csv` berisi tiga kolom yang sebenarnya **gelombang yang sama**, hanya dengan **titik nol acuan berbeda**. Selisih antar kolom konstan (hasil pengecekan terhadap data di repo):

| Kolom | Arti | Batam | Karimun | Natuna |
|---|---|---|---|---|
| **MSL** | Tinggi terhadap rata-rata muka laut. **Ini yang dipakai model dan aplikasi.** | acuan | acuan | acuan |
| **LAT** | Tinggi terhadap *Lowest Astronomical Tide* (air terendah yang mungkin terjadi secara astronomis). Nilainya hampir selalu ≥ 0. | MSL + 2,18 | MSL + 1,71 | MSL + 1,49 |
| **EST** | Tinggi terhadap acuan lain milik stasiun. Singkatannya tidak dijelaskan di dataset BMKG yang ada di repo ini, dan kolom ini tidak dipakai model. | MSL + 4,24 | MSL + 5,46 | MSL + 3,61 |

Untuk mengubah hasil prediksi ke acuan LAT (misalnya untuk pelayaran atau peta laut), **tambahkan** angka di tabel. Contoh Batam: surut −1,07 m terhadap MSL = 2,18 − 1,07 = **1,11 m di atas LAT**.

---

## Kenapa "Rentang ketinggian" bisa mendekati 3 m

Kartu **Rentang ketinggian** di halaman Prediksi dihitung sederhana:

```
Rentang ketinggian = nilai tertinggi − nilai terendah
                     dari seluruh titik prediksi pada periode yang dipilih
```

Jadi angka ini **bukan ketinggian satu gelombang**, melainkan jarak antara titik tertinggi dan terendah di seluruh periode (24 jam, 3, 7, atau 30 hari). **Makin panjang periode, makin besar rentangnya.** Ini perilaku fisik pasang surut yang benar, bukan kesalahan hitung.

### Penyebabnya: siklus pasang purnama dan pasang perbani

Tinggi pasang surut bukan satu gelombang tetap, tetapi gabungan banyak gelombang. Dua yang terbesar, **M2** (periode 12,421 jam, pengaruh bulan) dan **S2** (periode 12,000 jam, pengaruh matahari), sedikit berbeda periodenya sehingga bergantian saling menguatkan dan saling melemahkan. Satu siklus penuhnya:

```
1 / (1/12,000 − 1/12,421) ≈ 354 jam ≈ 14,8 hari
```

- Saat M2 dan S2 **menguatkan** → **pasang purnama** (*spring tide*): air naik paling tinggi dan turun paling rendah.
- Saat M2 dan S2 **melemahkan** → **pasang perbani** (*neap tide*): naik-turunnya paling kecil.

Dampaknya pada periode prediksi:

- **24 jam** hanya menangkap sebagian kecil dari satu siklus (sekitar 2 pasang dan 2 surut), sehingga rentang yang terlihat kecil.
- **7 hari** menangkap separuh siklus, rentang naik.
- **30 hari** menangkap sekitar **dua siklus penuh**, termasuk dua kali pasang purnama (puncak tertinggi) dan dua kali surut terendah, sehingga rentangnya paling besar dan mendekati rentang maksimum yang pernah tercatat.

### Bukti dari model dan data

Prediksi model yang dijalankan dari 2 Des 2026 pukul 12:00 WIB (contoh; angka akan berubah mengikuti kapan Anda membuka aplikasi karena posisi siklus berbeda):

| Periode | Batam | Karimun | Natuna |
|---|---|---|---|
| 24 jam | 1,89 m | 1,80 m | 1,18 m |
| 3 hari | 1,95 m | 1,83 m | 1,18 m |
| 7 hari | 2,77 m | 2,85 m | 1,64 m |
| 30 hari | **3,73 m** | **3,80 m** | **2,16 m** |

Rentang maksimum yang benar-benar tercatat di data BMKG (30 Sep – 30 Nov 2026):

| Lokasi | MSL terendah | MSL tertinggi | Rentang |
|---|---|---|---|
| Batam | −2,17 m | +1,57 m | 3,74 m |
| Karimun | −1,60 m | +1,99 m | 3,59 m |
| Natuna | −1,47 m | +0,71 m | 2,18 m |

Rentang prediksi 30 hari (3,73 m untuk Batam) hampir sama dengan rentang data aktual (3,74 m), jadi modelnya konsisten dengan kenyataan. Natuna lebih kecil (sekitar 2 m) karena amplitudenya memang lebih kecil, bukan karena model berbeda.

### Cara membaca rentang yang "lebih kecil dari 3 m"

Kalau pada periode 24 jam atau 3 hari rentangnya hanya sekitar 1,8 – 1,9 m, itu bisa karena sedang masa pasang perbani. Itu normal. Untuk melihat rentang terbesar yang mungkin terjadi, pilih periode **30 hari**.

---

## Glosarium istilah

### Istilah pasang surut

| Istilah | Penjelasan |
|---|---|
| **Pasang** | Muka air sedang di puncak (titik tertinggi lokal). |
| **Surut** | Muka air sedang di lembah (titik terendah lokal). |
| **MSL** (*Mean Sea Level*) | Rata-rata tinggi muka laut. Dipakai sebagai titik nol di aplikasi. |
| **LAT** (*Lowest Astronomical Tide*) | Muka air terendah yang bisa diprediksi secara astronomis. Dipakai sebagai acuan nol di peta laut. |
| **EST** | Kolom acuan lain di data BMKG (selisih tetap dari MSL). Tidak dipakai model. |
| **Rentang pasang surut** | Selisih tinggi antara air tertinggi dan terendah. Di kartu ringkasan: nilai maksimum − minimum pada periode terpilih. |
| **Pasang purnama** (*spring tide*) | Pasang surut terbesar; terjadi sekitar bulan baru dan bulan purnama saat gaya bulan dan matahari searah. |
| **Pasang perbani** (*neap tide*) | Pasang surut terkecil; terjadi sekitar bulan separuh (kuartal pertama dan ketiga). |
| **Semidiurnal** | Pola dua kali pasang dan dua kali surut per hari. |
| **Diurnal** | Pola satu kali pasang dan satu kali surut per hari. |
| **Campuran** (*mixed*) | Gabungan keduanya; dua pasang per hari dengan tinggi yang berbeda, atau kadang hanya satu. |
| **Konstituen** (komponen harmonik) | Satu gelombang sinus penyusun pasang surut dengan periode tetap, misalnya M2 atau K1. Pasang surut aktual adalah jumlah banyak konstituen. |
| **Bilangan Formzahl (F)** | `(K1 + O1) / (M2 + S2)`. Menentukan tipe pasang surut: F < 0,25 semidiurnal; 0,25 – 1,5 campuran condong harian ganda; 1,5 – 3 campuran condong harian tunggal; > 3 harian tunggal. |
| **WIB** | Waktu Indonesia Barat (UTC+7). Seluruh jam di aplikasi memakai WIB. |

### Tipe pasang surut tiap lokasi

Nilai F di bawah dihitung dari koefisien model produksi (perkiraan, karena data hanya 2 bulan):

| Lokasi | F | Tipe | Ciri yang terlihat |
|---|---|---|---|
| Batam | ≈ 0,65 | Campuran condong harian ganda | Umumnya 2 pasang dan 2 surut per hari |
| Karimun | ≈ 0,48 | Campuran condong harian ganda | Umumnya 2 pasang dan 2 surut per hari |
| Natuna | ≈ 1,90 | Campuran condong harian tunggal | Sering 1 pasang dan 1 surut per hari; lembah yang satu bisa masih positif |

### 11 komponen yang dipakai model

Periode (jam) diambil dari `src/compare.py`. Nama konstituen disamakan berdasarkan periode standar pasang surut; kode tidak memberi nama.

| Periode (jam) | Konstituen | Keterangan |
|---|---|---|
| 12,421 | M2 | Semiharian utama akibat bulan; komponen terbesar di Batam dan Karimun |
| 12,000 | S2 | Semiharian akibat matahari |
| 12,658 | N2 | Semiharian akibat orbit bulan yang elips |
| 11,967 | K2 | Semiharian akibat bulan dan matahari |
| 23,934 | K1 | Harian akibat bulan dan matahari; komponen terbesar di Natuna |
| 25,819 | O1 | Harian akibat bulan |
| 24,066 | P1 | Harian akibat matahari |
| 26,868 | Q1 | Harian akibat orbit bulan yang elips |
| 6,210 | M4 | Perairan dangkal (seperempat harian) |
| 6,103 | MS4 | Perairan dangkal (interaksi M2 dan S2) |
| 8,177 | (tidak dipetakan) | Komponen sepertiga harian; tidak diberi nama baku di kode |

### Istilah model dan statistik

| Istilah | Penjelasan |
|---|---|
| **Model Harmonik** | Regresi dengan fitur `sin` dan `cos` untuk tiap periode konstituen. Bisa dihitung untuk waktu kapan pun, sehingga prediksi selalu dimulai dari "sekarang". |
| **Ridge Regression** | Regresi linear dengan penalti agar koefisien tidak membesar berlebihan. |
| **Alpha (α) Ridge** | Kekuatan penalti Ridge. Makin besar, makin "dikekang". Model ini memakai 0,01 (Batam, Karimun) dan 10 (Natuna), dipilih dari kandidat 0,01; 0,1; 1; 10; 100 lewat validation. |
| **Train / Validation / Test** | Pembagian data berurutan waktu: 70% untuk melatih, 15% untuk memilih konfigurasi, 15% terakhir untuk ujian akhir. |
| **Fit** | Proses mencocokkan model ke data. |
| **Overfit** | Model terlalu menempel pada data latih sehingga buruk di data baru (misalnya polinomial berderajat tinggi). |
| **Baseline** | Model pembanding paling sederhana, misalnya selalu menebak rata-rata (Dummy Regressor). |
| **Linear / Polynomial Regression** | Model pembanding yang hanya menangkap tren waktu, bukan osilasi, sehingga gagal untuk pasang surut. |
| **Walk-forward** | Uji berulang: latih pada data awal, uji pada blok berikutnya, lalu geser maju. Meniru penggunaan nyata. |
| **Horizon backtest** | Uji seberapa akurat prediksi untuk 1, 3, 7, dan 30 hari ke depan. |
| **Fold** | Satu putaran uji (satu pasangan blok latih dan uji) pada walk-forward atau backtest. |
| **Hungarian algorithm** | Metode pencocokan satu-satu antara kejadian pasang/surut hasil prediksi dengan kejadian aktual (`linear_sum_assignment`). |
| **HL** | *High/Low*, yaitu kejadian pasang dan surut. |
| **Joblib** | Format file model yang disimpan di `models/`. |

---

## Cara kerja model

1. **Data**: BMKG, pengamatan tiap **10 menit**, 30 Sep – 30 Nov 2026 (8.928 baris per lokasi). Model dilatih pada kolom **MSL**.
2. **Fitur**: untuk tiap periode konstituen `T` (jam), waktu diubah menjadi `sin(2πt/T)` dan `cos(2πt/T)`, dengan `t` = jam sejak waktu acuan.
3. **Pemilihan konfigurasi**: beberapa konfigurasi harmonik (1, 2, 4, 11 komponen) dan nilai alpha dicoba pada data *validation*. Untuk ketiga lokasi, yang terpilih adalah **11 Komponen**.
4. **Model produksi**: setelah evaluasi selesai, model dilatih ulang memakai **seluruh data** lalu disimpan ke `models/tidecast_<lokasi>_v1.joblib`.
5. **Prediksi di aplikasi**: dibuat tiap 10 menit mulai dari waktu sekarang (WIB) untuk 1, 3, 7, atau 30 hari. Titik pasang dan surut dicari dari puncak dan lembah kurva.

---

## Evaluasi dan metrik

### Arti metrik

| Metrik | Arti | Cara baca |
|---|---|---|
| **MAE** | Rata-rata selisih mutlak prediksi vs aktual (meter). | Makin kecil makin baik. MAE 0,07 m berarti rata-rata meleset sekitar 7 cm. |
| **RMSE** | Akar rata-rata selisih kuadrat (meter). | Seperti MAE, tapi kesalahan besar dihukum lebih berat. |
| **R²** | Seberapa banyak variasi data yang dijelaskan model. | 1 = sempurna; 0 = sama buruknya dengan menebak rata-rata; negatif = lebih buruk dari menebak rata-rata. |
| **NRMSE** | RMSE dibagi rentang MSL data latih, dalam persen. | Kesalahan relatif terhadap rentang pasang surut lokasi tersebut. |

### Hasil pada data test (model produksi, 11 Komponen)

| Lokasi | Alpha | MAE | RMSE | R² | NRMSE |
|---|---|---|---|---|---|
| Batam | 0,01 | 0,0679 m | 0,0812 m | 0,9933 | 2,28% |
| Karimun | 0,01 | 0,0790 m | 0,1009 m | 0,9882 | 2,92% |
| Natuna | 10 | 0,0602 m | 0,0699 m | 0,9876 | 3,58% |

### Perbandingan dengan model lain (Batam, data test)

| Model | RMSE | R² |
|---|---|---|
| Harmonik 11 Komponen | 0,081 m | 0,993 |
| Harmonik 4 Komponen | 0,234 m | 0,944 |
| Diurnal + Semidiurnal | 0,464 m | 0,780 |
| Semidiurnal saja | 0,611 m | 0,619 |
| Linear / Polynomial / Dummy | ≈ 0,99 m | ≈ 0 |

Linear dan Polynomial punya R² mendekati 0 karena hanya menangkap tren, sedangkan pasang surut berosilasi. Hasil lengkap ada di `reports/comparison/`.

### Akurasi waktu pasang/surut (walk-forward, 11 Komponen)

Toleransi pencocokan: jika pasang/surut prediksi berselisih ≤ 60 menit dari kejadian aktual, dianggap cocok.

| Lokasi | Precision HL | Recall HL | Rata-rata selisih waktu | Rata-rata selisih tinggi |
|---|---|---|---|---|
| Batam | 100% | 100% | 9,8 menit | 0,049 m |
| Karimun | 100% | 100% | 13,6 menit | 0,073 m |
| Natuna | 95,2% | 99,2% | 14,3 menit | 0,044 m |

- **Precision HL**: dari semua pasang/surut yang diprediksi, berapa persen yang cocok dengan kejadian nyata.
- **Recall HL**: dari semua pasang/surut nyata, berapa persen yang berhasil ditemukan model.

---

## Struktur proyek

```
app.py                 Dashboard Streamlit (Prediksi, Dataset, Perbandingan Model)
assets/css/            Gaya tampilan
data/                  Dataset BMKG per lokasi (lihat data/README.md)
models/                Model produksi (.joblib) per lokasi
reports/               Laporan evaluasi (CSV dan grafik HTML)
  comparison/          Perbandingan model, metrik test, seleksi validation
  horizon_backtest/    Akurasi menurut panjang prediksi
src/
  data_loader.py       Memuat dan memvalidasi CSV BMKG
  model.py             Fitur harmonik dan fungsi prediksi
  predict.py           Pembuatan prediksi dan pemuatan model
  forecast_summary.py  Pencarian titik pasang dan surut
  train.py             Pelatihan model produksi
  compare.py           Perbandingan semua model
  comparison.py        Data perbandingan untuk halaman aplikasi
  evaluate_splits.py   Metrik per pembagian data
  walk_forward.py      Uji walk-forward
  horizon_backtest.py  Uji menurut horizon prediksi
  plot_horizon_backtest.py  Grafik horizon backtest
```

Tab **Prediksi** hanya membutuhkan folder `models/`. Tab **Dataset**, **Perbandingan Model**, dan `python -m src.train` membutuhkan folder `data/`.

---

## Keterbatasan

- **Bukan prakiraan cuaca laut.** Model tidak memasukkan angin, tekanan udara, gelombang badai, atau banjir rob. Kenaikan air akibat cuaca tidak akan terlihat di prediksi, jadi jangan dipakai sebagai satu-satunya dasar keputusan keselamatan pelayaran atau evakuasi.
- **Data latih hanya sekitar 2 bulan** (30 Sep – 30 Nov 2026). Komponen yang berubah musiman atau tahunan tidak bisa dipelajari dari rentang sependek ini, dan beberapa komponen yang periodenya berdekatan (misalnya K1 dengan P1, atau S2 dengan K2) kurang terpisah dengan baik.
- **Akurasi jangka panjang baru diuji terbatas.** Pada horizon backtest, periode 30 hari hanya punya 1 fold, jadi angkanya belum sekuat uji 1 – 7 hari.
- **Estimasi, bukan nilai resmi.** Untuk jadwal resmi, rujuk BMKG.
- **Zona waktu**: seluruh waktu memakai WIB (UTC+7).
