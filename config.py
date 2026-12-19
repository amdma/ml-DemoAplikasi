"""Konfigurasi aplikasi dan registri dataset.

Semua asumsi tentang struktur dataset ada di sini, dan divalidasi terhadap file
asli saat dibaca (lihat services/data_service.py). Jika kolom yang diharapkan
tidak ada di file, aplikasi memberi pesan error yang jelas.
"""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "datasets"
MODEL_DIR = BASE_DIR / "models"

# Pengaturan train/test split (PROJECT_SPEC: default 80:20, rentang 60:40 - 90:10).
DEFAULT_TRAIN_SIZE = 0.80
MIN_TRAIN_SIZE = 0.60
MAX_TRAIN_SIZE = 0.90
DEFAULT_RANDOM_STATE = 0
MAX_RANDOM_STATE = 2**32 - 1

PREVIEW_ROWS = 10

# Pengaturan KNN (dipakai untuk dataset klasifikasi).
DEFAULT_KNN_NEIGHBORS = 3
MAX_KNN_NEIGHBORS = 50
KNN_WEIGHTS = ("uniform", "distance")

# Categorical NB pada fitur kontinu (Iris) butuh diskretisasi: jumlah bin per fitur.
DEFAULT_NB_BINS = 5
MIN_NB_BINS = 2
MAX_NB_BINS = 20

# Daftar algoritma yang tersedia per dataset.
KNN = {"id": "knn", "name": "K-Nearest Neighbors"}
LINEAR_REGRESSION = {"id": "linear_regression", "name": "Linear Regression"}
GAUSSIAN_NB = {"id": "gaussian_nb", "name": "Gaussian Naive Bayes"}
CATEGORICAL_NB = {"id": "categorical_nb", "name": "Categorical Naive Bayes"}

# Setiap kolom: (nama_kolom_di_file, key_internal, label_tampilan, satuan).
# Nama kolom di file dinormalisasi (spasi ganda -> satu spasi) sebelum dicocokkan.
DATASETS = {
    "concrete": {
        "name": "Concrete Compressive Strength",
        "task": "regression",
        "description": "Compressive strength of concrete from its mix composition and age.",
        "file": "Concrete_Data.xls",
        "reader": {"sheet_name": 0},
        "columns": [
            ("Cement (component 1)(kg in a m^3 mixture)", "cement", "Cement", "kg/m³"),
            ("Blast Furnace Slag (component 2)(kg in a m^3 mixture)", "blast_furnace_slag", "Blast furnace slag", "kg/m³"),
            ("Fly Ash (component 3)(kg in a m^3 mixture)", "fly_ash", "Fly ash", "kg/m³"),
            ("Water (component 4)(kg in a m^3 mixture)", "water", "Water", "kg/m³"),
            ("Superplasticizer (component 5)(kg in a m^3 mixture)", "superplasticizer", "Superplasticizer", "kg/m³"),
            ("Coarse Aggregate (component 6)(kg in a m^3 mixture)", "coarse_aggregate", "Coarse aggregate", "kg/m³"),
            ("Fine Aggregate (component 7)(kg in a m^3 mixture)", "fine_aggregate", "Fine aggregate", "kg/m³"),
            ("Age (day)", "age", "Age", "days"),
            ("Concrete compressive strength(MPa, megapascals)", "strength", "Compressive strength", "MPa"),
        ],
        "target": "strength",
        "identifiers": [],
        "algorithms": [LINEAR_REGRESSION],
        "non_negative_inputs": True,  # komposisi dan umur tidak mungkin negatif
        "pending_message": None,
    },
    "house": {
        "name": "House Price",
        "task": "regression",
        "description": "House price from floor area, rooms, age and distance to the city center.",
        "file": "DatasetHargaRumah.xlsx",
        "reader": {"sheet_name": 0},  # Sheet2 hanya berisi catatan rentang data
        "columns": [
            ("luas_m2", "luas_m2", "Floor area", "m²"),
            ("kamar", "kamar", "Bedrooms", ""),
            ("kamar_mandi", "kamar_mandi", "Bathrooms", ""),
            ("usia_rumah", "usia_rumah", "House age", "years"),
            ("jarak_kota_km", "jarak_kota_km", "Distance to city center", "km"),
            ("harga_juta", "harga_juta", "Price", "juta Rp"),
        ],
        "target": "harga_juta",
        "identifiers": [],
        "algorithms": [LINEAR_REGRESSION],
        "non_negative_inputs": True,  # luas, jumlah ruangan, usia, dan jarak tidak mungkin negatif
        "pending_message": None,
    },
    "balance": {
        "name": "Balance Scale",
        "task": "classification",
        "description": "Tip of a balance scale (left, balanced, right) from weights and distances on each side.",
        "file": "balance-scale.csv",
        # File tidak punya header; nama kolom mengikuti dokumentasi UCI Balance Scale.
        "reader": {"header": None, "names": ["class", "left_weight", "left_distance", "right_weight", "right_distance"]},
        "columns": [
            ("class", "class", "Class", ""),
            ("left_weight", "left_weight", "Left weight", ""),
            ("left_distance", "left_distance", "Left distance", ""),
            ("right_weight", "right_weight", "Right weight", ""),
            ("right_distance", "right_distance", "Right distance", ""),
        ],
        "target": "class",
        "identifiers": [],
        "algorithms": [KNN, GAUSSIAN_NB, CATEGORICAL_NB],
        "strict_range": True,  # nilai di luar 1-5 bukan input yang valid untuk skala ini
        "class_names": {"L": "Left", "B": "Balanced", "R": "Right"},
        "pending_message": None,
    },
    "iris": {
        "name": "Iris",
        "task": "classification",
        "description": "Iris species from sepal and petal measurements.",
        "file": "Iris.csv",
        "reader": {"encoding": "utf-8-sig"},  # file memakai BOM UTF-8
        "columns": [
            ("Id", "id", "Id", ""),
            ("SepalLengthCm", "sepal_length", "Sepal length", "cm"),
            ("SepalWidthCm", "sepal_width", "Sepal width", "cm"),
            ("PetalLengthCm", "petal_length", "Petal length", "cm"),
            ("PetalWidthCm", "petal_width", "Petal width", "cm"),
            ("Species", "species", "Species", ""),
        ],
        "target": "species",
        "identifiers": ["id"],  # nomor baris, bukan fitur
        "algorithms": [KNN, GAUSSIAN_NB, CATEGORICAL_NB],
        "non_negative_inputs": True,  # ukuran bunga tidak mungkin negatif
        "pending_message": None,
    },
}
