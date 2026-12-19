# ML Playground

Aplikasi web lokal (Flask) untuk menjelajahi empat dataset tabular dan melatih model Machine Learning.
Satu halaman dashboard dengan navigasi dataset (sidebar + tab). Konten menyesuaikan dataset yang dipilih.

**Status implementasi**

| Dataset | Tugas | Algoritma |
|---|---|---|
| Concrete Compressive Strength | Regresi | Linear Regression |
| House Price | Regresi | Linear Regression |
| Balance Scale | Klasifikasi | KNN, Gaussian Naive Bayes, Categorical Naive Bayes |
| Iris | Klasifikasi | KNN, Gaussian Naive Bayes, Categorical Naive Bayes |

Di Balance Scale dan Iris, kedua varian Naive Bayes (Gaussian dan Categorical) tersedia sehingga bisa dibandingkan
langsung lewat panel **Compare Naive Bayes**. Linear Regression tidak dipakai untuk dataset klasifikasi.

## Struktur folder

```text
ml_playground/
├── app.py                      # Flask: routes + penanganan error
├── config.py                   # Registri dataset, rentang split, default
├── requirements.txt
├── README.md
├── PROJECT_SPEC.md
├── datasets/                   # 4 file data asli (hanya dibaca, tidak diubah)
│   ├── Concrete_Data.xls
│   ├── DatasetHargaRumah.xlsx
│   ├── balance-scale.csv
│   └── Iris.csv
├── models/                     # model hasil training (.joblib)
├── services/
│   ├── data_service.py         # membaca dataset, metadata, preview
│   ├── training_service.py     # split, Linear Regression, metrik, penyimpanan model
│   ├── prediction_service.py   # validasi input + prediksi
│   ├── visualization_service.py# grafik Matplotlib/Seaborn
│   └── errors.py
├── templates/index.html
├── static/css/style.css
├── static/js/app.js
└── tests/test_api.py
```

## Instalasi

Butuh Python 3.10+.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Menjalankan

```bash
python app.py
```

Buka http://127.0.0.1:5000. Port bisa diganti: `PORT=8000 python app.py`.

## Cara memakai training (Concrete dan House Price)

1. Pilih **Concrete Compressive Strength** atau **House Price** di sidebar atau tab.
2. Di panel **Model**, atur rasio train:test (60:40 sampai 90:10, default 80:20) dan **random state** (default 42).
3. Tekan **Train model**.
4. Panel **Evaluation** menampilkan MAE, MSE, RMSE, R² (dihitung pada data test) dan koefisien model.
   Panel **Visualizations** menampilkan Actual vs Predicted, Residual, distribusi target, dan korelasi.

Model disimpan di memori selama server berjalan dan ke `models/<dataset>_<algoritma>.joblib` (mis. `concrete_linear_regression.joblib`).
Setelah server dihentikan, model harus dilatih ulang.

## Cara memakai training dan perbandingan (Iris, Balance Scale)

1. Pilih dataset, lalu pilih algoritma di panel **Model** (KNN, Gaussian NB, atau Categorical NB).
2. Atur split dan random state (split klasifikasi *stratified*, proporsi kelas terjaga).
   Parameter khusus: KNN punya `k` dan `weights`; Categorical NB di Iris punya jumlah bin per fitur.
3. Tekan **Train model**. Panel **Evaluation** menampilkan Accuracy, Precision, Recall, F1 (macro) dan tabel per kelas.
   Panel **Visualizations** menampilkan confusion matrix, metrik per kelas, dan distribusi kelas.
4. Untuk membandingkan dua varian NB, tekan **Train both and compare** di panel **Compare Naive Bayes**.
   Kedua model dilatih dengan split dan random state yang *sama*, lalu dinilai pada baris test yang sama.
   Hasilnya tabel metrik (nilai tertinggi disorot) dan grafik perbandingan, termasuk F1 per kelas.
   Setelah itu kedua model juga bisa dipakai untuk prediksi.

## Cara memakai prediksi

1. Latih model yang dipilih terlebih dahulu. Jika belum, tombol Predict menampilkan pesan bahwa model belum dilatih.
2. Di panel **Predict**, isi semua input (nilai awal adalah median data asli, bukan nilai prediksi).
3. Tekan **Predict**. Concrete menampilkan hasil dalam MPa, House Price dalam juta Rp; dataset klasifikasi menampilkan kelas hasil prediksi
   beserta probabilitas tiap kelas dari model yang dipilih.
4. Input kosong, bukan angka, atau tidak valid ditolak (Balance Scale hanya menerima bilangan bulat 1 sampai 5).
   Input numerik di luar rentang data training tetap diproses tetapi disertai peringatan ekstrapolasi.

## API

| Endpoint | Fungsi |
|---|---|
| `GET /api/datasets` | Metadata, skema terdeteksi, rentang fitur, daftar algoritma, status tiap model (`models`) |
| `GET /api/datasets/<id>/preview` | Jumlah baris/kolom, tipe, missing values, 10 baris pertama, statistik deskriptif |
| `GET /api/datasets/<id>/results?algorithm=<id>` | Hasil training terakhir pada sesi ini (`null` jika belum) |
| `POST /api/train` | `{"dataset","algorithm","train_size","random_state","params"}` → metrik, data grafik, gambar grafik. `algorithm` boleh dikosongkan (default: algoritma pertama dataset). `params`: `n_neighbors`, `weights` (KNN), `n_bins` (Categorical NB pada fitur kontinu) |
| `POST /api/compare` | `{"dataset","algorithms","train_size","random_state","params"}` → melatih beberapa algoritma dengan split yang sama (default Gaussian NB + Categorical NB), mengembalikan tabel metrik, `best` per metrik, dan grafik. Hanya untuk klasifikasi |
| `GET /api/datasets/<id>/comparison` | Perbandingan terakhir pada sesi ini (`null` jika belum) |
| `POST /api/predict` | `{"dataset","algorithm","values":{...}}` → prediksi (nilai atau kelas + probabilitas), satuan, peringatan |

Error selalu JSON `{"status":"error","message":...}` dengan kode HTTP sesuai
(400 input salah, 404 dataset tidak dikenal, 409 model belum dilatih).
Stack trace tidak dikirim ke browser; hanya tampil di terminal server.

## Hasil pemeriksaan dataset

| File | Bentuk | Catatan |
|---|---|---|
| `Concrete_Data.xls` | 1030 × 9 | Sheet1 saja (Sheet2, Sheet3 kosong). Tanpa missing value. 8 fitur + kekuatan tekan (MPa). Beberapa nama kolom berisi spasi ganda; dinormalisasi saat dibaca. |
| `DatasetHargaRumah.xlsx` | 1500 × 6 | Sheet1 berisi data; Sheet2 hanya catatan rentang data. Target `harga_juta` (juta Rupiah, sesuai catatan di Sheet2). Tanpa missing value. |
| `balance-scale.csv` | 625 × 5 | **Tanpa header.** Kolom pertama kelas (L=288, R=288, B=49), 4 kolom numerik 1–5. |
| `Iris.csv` | 150 × 6 | UTF-8 dengan BOM. `Id` hanya nomor baris (tidak dipakai sebagai fitur). Target `Species` (3 kelas × 50). |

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

## Asumsi yang perlu dikonfirmasi

- Nama kolom Balance Scale (`class`, `left_weight`, `left_distance`, `right_weight`, `right_distance`) mengikuti dokumentasi UCI karena file tidak punya header.
- Categorical NB di Iris memerlukan diskretisasi fitur; pilihan bin sama lebar dengan default 5 bin adalah keputusan implementasi (bisa diubah di UI).

## Pengujian

```bash
python -m unittest discover -s tests -v
```

Tes memakai dataset asli: bentuk keempat dataset, akurasi dan metrik setiap kombinasi dataset dan algoritma
dibandingkan dengan perhitungan scikit-learn independen langsung dari file, split yang identik pada perbandingan NB,
validasi parameter dan input, pesan model belum dilatih, serta penolakan Linear Regression untuk dataset klasifikasi.
