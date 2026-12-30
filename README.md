# ML-playground - Interactive Machine Learning Web App

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-Web%20App-000000?logo=flask&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikit-learn&logoColor=white)

Aplikasi web interaktif berbasis **Flask** untuk menjelajahi enam dataset (regresi, klasifikasi, dan clustering) dan melatih model Machine Learning.
Satu halaman dengan navigasi dataset. Konten menyesuaikan dataset yang dipilih.

**Live Demo:** https://ml-demoaplikasi.onrender.com

## Fitur Utama

- **Eksplorasi Data Instan:** Menampilkan jumlah baris/kolom, tipe data, deteksi _missing values_, statistik deskriptif, dan pratinjau 10 baris pertama dari tiap dataset.
- **Pelatihan Model Kustom:** Pengaturan rasio _train-test split_ (`60:40` hingga `90:10`, _default_ `80:20`), _random state_ (_default_ `0`), dan _hyperparameter_ (nilai `k` & `weights` pada KNN, serta jumlah _bin_ pada Categorical Naive Bayes, `C`, `kernel`, `gamma` pada SVM). DBSCAN memakai `eps` dan `min_samples` tanpa _split_.
- **Komparasi Naive Bayes:** Melatih varian Gaussian dan Categorical pada _split_ dan _random state_ yang identik (Iris dan Balance Scale) untuk membandingkan metrik secara objektif beserta sorotan nilai terbaik.
- **Visualisasi Evaluasi:**
  - _Regresi:_ _Actual vs Predicted_, _Residual Plot_, distribusi target, dan korelasi fitur.
  - _Klasifikasi:_ _Confusion Matrix_, metrik per kelas, distribusi kelas, serta grafik perbandingan antarmodel (termasuk F1 per kelas).
  - _Clustering:_ _k-distance plot_, scatter cluster, dan jumlah pelanggan per cluster.
- **Prediksi Real-Time:** Setiap fitur punya _slider_ dan kotak angka yang tersinkron. Validasi input ketat (menolak input kosong, non-numerik, atau di luar aturan domain) serta peringatan otomatis jika nilai berada di luar rentang data latih (_extrapolation warning_).

---

## Dataset & Algoritma

| Dataset                           | File                     | Bentuk    | Tugas       | Algoritma                        | Catatan                                                                           |
| --------------------------------- | ------------------------ | --------- | ----------- | -------------------------------- | --------------------------------------------------------------------------------- |
| **Concrete Compressive Strength** | `Concrete_Data.xls`      | 1.030 × 9 | Regresi     | Linear Regression                | Satuan target: **MPa**. _Sheet1_ saja; spasi ganda pada nama kolom dinormalisasi. |
| **House Price**                   | `DatasetHargaRumah.xlsx` | 1.500 × 6 | Regresi     | Linear Regression                | Target `harga_juta` (**juta Rp**). _Sheet2_ hanya catatan rentang.                |
| **Balance Scale**                 | `balance-scale.csv`      | 625 × 5   | Klasifikasi | KNN, Gaussian NB, Categorical NB | **Tanpa header**. Kelas `L` (288), `R` (288), `B` (49); fitur `1–5`.              |
| **Iris Species**                  | `Iris.csv`               | 150 × 6   | Klasifikasi | KNN, Gaussian NB, Categorical NB | UTF-8 BOM. `Id` diabaikan; target `Species` (3 × 50).                             |
| `online_retail_rfm.csv` | 4338 × 4 | `CustomerID`, `Recency`, `Frequency`, `Monetary`. |
| `Dry_Bean_Dataset.xlsx` | 13611 × 17 | 16 fitur numerik + `Class`; 68 baris duplikat, tanpa missing value. |
| **Online Retail** | `online_retail_rfm.csv` | 4.338 × 4 | Clustering | DBSCAN | Data RFM hasil cleaning `Online_Retail.xlsx`; `CustomerID` diabaikan. |
| **Dry Bean** | `Dry_Bean_Dataset.xlsx` | 13.611 × 17 | Klasifikasi | SVM | 68 duplikat dibuang (13.543 baris); 7 kelas. |

> Catatan: Linear Regression tidak digunakan untuk dataset klasifikasi.

---

## Online Retail (DBSCAN)

`datasets/online_retail_rfm.csv` (4338 pelanggan) dibuat dari `Online_Retail.xlsx` dengan `python scripts/prepare_online_retail.py Online_Retail.xlsx`. `eps` (default 0.5) dan `min_samples` (default 5) bisa diubah di UI. Uji pelanggan baru bersifat pendekatan: ikut cluster core point terdekat jika jaraknya <= eps, selain itu Noise.

## Dry Bean (SVM)

`datasets/Dry_Bean_Dataset.xlsx`, 68 duplikat dibuang (13543 baris). StandardScaler + SVC; `C`, `kernel`, `gamma` bisa diubah di UI (default 1, rbf, scale). Split 80:20, random state 42 menghasilkan akurasi 0.921, sama dengan notebook.

## Struktur folder

```text
ml_playground/
├── app.py                      # Flask: routes + penanganan error
├── config.py                   # Registri dataset, rentang split, default
├── requirements.txt
├── README.md
├── PROJECT_SPEC.md
├── datasets/                   # file data (hanya dibaca aplikasi)
│   ├── Concrete_Data.xls
│   ├── DatasetHargaRumah.xlsx
│   ├── balance-scale.csv
│   ├── Iris.csv
│   ├── online_retail_rfm.csv
│   └── Dry_Bean_Dataset.xlsx
├── scripts/
│   └── prepare_online_retail.py  # xlsx mentah -> data RFM
├── models/                     # model hasil training (.joblib)
├── services/
│   ├── data_service.py         # membaca dataset, metadata, preview
│   ├── training_service.py     # split, training, metrik, penyimpanan model
│   ├── prediction_service.py   # validasi input + prediksi
│   ├── visualization_service.py# grafik Matplotlib/Seaborn
│   ├── clustering_service.py   # DBSCAN
│   └── errors.py
├── templates/index.html
├── static/css/style.css
├── static/js/app.js
└── tests/test_api.py
```

---

## Instalasi & Menjalankan Lokal

Prasyarat: **Python 3.10+**

```bash
# 1. Clone repositori
git clone https://github.com/amdma/ml-DemoAplikasi.git
cd ml-DemoAplikasi

# 2. Buat & aktifkan virtual environment
python -m venv .venv
source .venv/bin/activate        # macOS / Linux
.venv\Scripts\activate         # Windows

# 3. Pasang dependensi
pip install -r requirements.txt

# 4. Jalankan server
python app.py
```

Buka `http://127.0.0.1:5000` (atau ganti _port_ dengan `PORT=8000 python app.py`).

---

## Panduan Penggunaan

### 1. Regresi (Concrete & House Price)

1. Pilih **Concrete Compressive Strength** atau **House Price** di _sidebar_ atau tab.
2. Atur _train-test split_ (`60:40`–`90:10`) dan _random state_ di panel **Model**, lalu klik **Train model**.
3. Cek **MAE, MSE, RMSE, R²** (pada data _test_) serta koefisien model di panel **Evaluation**, dan grafik diagnostik di panel **Visualizations**.

### 2. Klasifikasi & Komparasi (Iris & Balance Scale)

1. Pilih dataset dan algoritma (**KNN**, **Gaussian NB**, atau **Categorical NB**), lalu klik **Train model** (menggunakan _stratified split_).
2. Lihat **Accuracy, Precision, Recall, F1 (macro)**, tabel per kelas, dan grafik evaluasi.
3. Untuk membandingkan varian Naive Bayes secara _head-to-head_, klik **Train both and compare** di panel **Compare Naive Bayes** agar kedua model diuji pada baris _test_ yang sama.

### 3. Simulasi Prediksi

1. Pastikan model sudah dilatih (jika belum, aplikasi mengembalikan status konflik `409`).
2. Isi nilai fitur di panel **Predict** (nilai awal menggunakan median data asli).
3. Klik **Predict** untuk melihat hasil (MPa, juta Rp, kelas + probabilitas (SVM: kelas saja), atau cluster/Noise) beserta peringatan jika ada fitur di luar rentang data latih.

### 4. Clustering (Online Retail)

Atur `eps` dan `min_samples`, klik **Train model**, lalu cek jumlah cluster, noise, silhouette, dan median per cluster. Dry Bean dilatih seperti klasifikasi lain (pilih `C`, `kernel`, `gamma`), tanpa panel perbandingan.

> **Penyimpanan model:** Model tersimpan di memori sesi aktif dan ke `models/<dataset>_<algoritma>.joblib` (mis. `concrete_linear_regression.joblib`). Setelah _server_ dihentikan, latih ulang bila diperlukan.

---

## Keputusan preprocessing

**Concrete dan House Price (Linear Regression)**

- Semua kolom numerik dan tidak ada missing value di file asli. Kalau ada, baris tersebut dibuang **sebelum** split dan jumlahnya dilaporkan di UI.
- Linear Regression (OLS) tidak butuh scaling, jadi tidak ada transformer yang di-fit.
- Model hanya di-fit pada data training; metrik dihitung pada data test.
- Grafik korelasi dan distribusi target bersifat deskriptif (seluruh data) dan tidak masuk ke model.

**Klasifikasi (Iris, Balance Scale)**

- Split memakai `stratify` agar proporsi kelas terjaga (kelas B di Balance Scale hanya 49 dari 625 baris).
- **KNN:** fitur distandarkan dengan `StandardScaler` di dalam `Pipeline`, jadi scaler hanya belajar dari data training (tanpa leakage).
- **Gaussian NB:** tanpa preprocessing. Pada Balance Scale angka 1 sampai 5 diperlakukan sebagai nilai kontinu.
  Asumsi Gaussian memang kurang pas untuk data diskret, dan itu ikut terlihat di perbandingan.
- **Categorical NB:** Balance Scale sudah berupa kategori bilangan bulat, jadi dipakai langsung. Iris kontinu, jadi fitur
  didiskretisasi dengan `KBinsDiscretizer` (bin sama lebar, default 5) di dalam `Pipeline`; batas bin dipelajari dari data
  training saja dan nilai di luar rentang training masuk ke bin paling ujung. Hasil Categorical NB di Iris karena itu
  bergantung pada jumlah bin.
- Perbandingan memakai metrik macro (rata-rata semua kelas sama bobot). Accuracy bisa menyesatkan pada kelas yang
  tidak seimbang, sehingga UI menampilkan F1 per kelas dan memberi catatan bila ada kelas dengan F1 = 0.

Urutan fitur saat prediksi sama dengan saat training (disimpan bersama model), dan rentang fitur untuk peringatan
ekstrapolasi dihitung dari data training saja.

**Online Retail (DBSCAN):** `log1p` lalu `StandardScaler`, tanpa split.

**Dry Bean (SVM):** `StandardScaler` di dalam `Pipeline`, _stratified split_.

## Asumsi yang perlu dikonfirmasi

- Nama kolom Balance Scale (`class`, `left_weight`, `left_distance`, `right_weight`, `right_distance`) mengikuti dokumentasi UCI karena file tidak punya header.
- Categorical NB di Iris memerlukan diskretisasi fitur; pilihan bin sama lebar dengan default 5 bin adalah keputusan implementasi (bisa diubah di UI).

## API

| Endpoint                                        | Fungsi                                                                                                                                                                                                                                                          |
| ----------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `GET /api/datasets`                             | Metadata, skema terdeteksi, rentang fitur, daftar algoritma, status tiap model (`models`)                                                                                                                                                                       |
| `GET /api/datasets/<id>/preview`                | Jumlah baris/kolom, tipe, missing values, 10 baris pertama, statistik deskriptif                                                                                                                                                                                |
| `GET /api/datasets/<id>/results?algorithm=<id>` | Hasil training terakhir pada sesi ini (`null` jika belum)                                                                                                                                                                                                       |
| `POST /api/train`                               | `{"dataset","algorithm","train_size","random_state","params"}` → metrik, data grafik, gambar grafik. `algorithm` boleh dikosongkan (default: algoritma pertama dataset). `params`: `n_neighbors`, `weights` (KNN), `n_bins` (Categorical NB pada fitur kontinu), `C`, `kernel`, `gamma` (SVM), `eps`, `min_samples` (DBSCAN, tanpa `train_size`) |
| `POST /api/compare`                             | `{"dataset","algorithms","train_size","random_state","params"}` → melatih beberapa algoritma dengan split yang sama (default Gaussian NB + Categorical NB), mengembalikan tabel metrik, `best` per metrik, dan grafik. Hanya untuk klasifikasi                  |
| `GET /api/datasets/<id>/comparison`             | Perbandingan terakhir pada sesi ini (`null` jika belum)                                                                                                                                                                                                         |
| `POST /api/predict`                             | `{"dataset","algorithm","values":{...}}` → prediksi (nilai kelas + probabilitas, atau cluster), satuan, peringatan                                                                                                                                                       |

Error selalu JSON `{"status":"error","message":...}` dengan kode HTTP sesuai
(400 input salah, 404 dataset tidak dikenal, 409 model belum dilatih).
Stack trace tidak dikirim ke browser; hanya tampil di terminal server.

## Hasil pemeriksaan dataset

| File                     | Bentuk   | Catatan                                                                                                                                                      |
| ------------------------ | -------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `Concrete_Data.xls`      | 1030 × 9 | Sheet1 saja (Sheet2, Sheet3 kosong). Tanpa missing value. 8 fitur + kekuatan tekan (MPa). Beberapa nama kolom berisi spasi ganda; dinormalisasi saat dibaca. |
| `DatasetHargaRumah.xlsx` | 1500 × 6 | Sheet1 berisi data; Sheet2 hanya catatan rentang data. Target `harga_juta` (juta Rupiah, sesuai catatan di Sheet2). Tanpa missing value.                     |
| `balance-scale.csv`      | 625 × 5  | **Tanpa header.** Kolom pertama kelas (L=288, R=288, B=49), 4 kolom numerik 1–5.                                                                             |
| `Iris.csv`               | 150 × 6  | UTF-8 dengan BOM. `Id` hanya nomor baris (tidak dipakai sebagai fitur). Target `Species` (3 kelas × 50).                                                     |

## Pengujian

```bash
python -m unittest discover -s tests -v
```

Menguji bentuk seluruh dataset, kesesuaian metrik terhadap perhitungan `scikit-learn` langsung, _split_ identik pada perbandingan NB, validasi parameter/input, status model belum dilatih, serta penolakan Linear Regression untuk klasifikasi.
