"""Training model (regresi dan klasifikasi) + penyimpanan model selama sesi berjalan.

Keputusan preprocessing (didokumentasikan di README):
- Semua fitur numerik. Baris dengan nilai kosong (jika ada) dibuang SEBELUM split dan
  jumlahnya dilaporkan. Di keempat file asli tidak ada missing value.
- Linear Regression, Gaussian NB dan Categorical NB tidak memakai scaling.
- KNN berbasis jarak, jadi memakai StandardScaler di dalam Pipeline. Scaler hanya di-fit
  pada data training, sehingga tidak ada data leakage dari data test.
- Klasifikasi memakai split stratified agar proporsi kelas terjaga (penting untuk Balance
  Scale: kelas B hanya 49 dari 625 baris).
- Categorical NB butuh fitur kategorikal. Balance Scale sudah berupa bilangan bulat 1-5, jadi
  dipakai langsung; jumlah kategori diambil dari nilai maksimum seluruh dataset (hanya batas
  kategori, bukan statistik yang dipelajari). Iris kontinu, jadi fitur didiskretisasi dengan
  KBinsDiscretizer (bin sama lebar) di dalam Pipeline: batas bin dipelajari dari data training
  saja, nilai di luar rentang training masuk ke bin paling ujung.
- Gaussian NB pada Balance Scale memperlakukan angka 1-5 sebagai nilai kontinu (asumsi Gaussian
  kurang cocok untuk data diskret; itulah salah satu hal yang tampak di perbandingan NB).
- Rentang fitur untuk peringatan ekstrapolasi dihitung dari data TRAINING saja.
- Korelasi, distribusi target, dan distribusi kelas bersifat deskriptif (seluruh data).
"""
import math
import threading
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from sklearn.svm import SVC
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, mean_absolute_error,
                             mean_squared_error, precision_recall_fscore_support, r2_score)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import CategoricalNB, GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import KBinsDiscretizer, StandardScaler

import config
from services import clustering_service, data_service, visualization_service
from services.errors import ServiceError

_lock = threading.Lock()
_sessions = {}  # (dataset_id, algorithm_id) -> {"bundle": {...}, "result": {...}}
_comparisons = {}  # dataset_id -> hasil perbandingan terakhir


# ---------- Validasi parameter ----------

def parse_params(train_size, random_state):
    try:
        if isinstance(train_size, bool):
            raise ValueError
        train_size = float(train_size)
    except (TypeError, ValueError):
        raise ServiceError("train_size must be a number between 0.60 and 0.90.", 400)
    if not math.isfinite(train_size) or not (config.MIN_TRAIN_SIZE - 1e-9 <= train_size <= config.MAX_TRAIN_SIZE + 1e-9):
        raise ServiceError(f"train_size must be between {config.MIN_TRAIN_SIZE:.2f} and "
                           f"{config.MAX_TRAIN_SIZE:.2f} (60:40 to 90:10).", 400)
    try:
        if isinstance(random_state, bool):
            raise ValueError
        as_float = float(random_state)
        if not as_float.is_integer():
            raise ValueError
        random_state = int(as_float)
    except (TypeError, ValueError):
        raise ServiceError("random_state must be a whole number.", 400)
    if not 0 <= random_state <= config.MAX_RANDOM_STATE:
        raise ServiceError(f"random_state must be between 0 and {config.MAX_RANDOM_STATE}.", 400)
    return train_size, random_state


def parse_knn_params(params):
    params = params or {}
    if not isinstance(params, dict):
        raise ServiceError("params must be an object.", 400)
    raw_k = params.get("n_neighbors", config.DEFAULT_KNN_NEIGHBORS)
    try:
        if isinstance(raw_k, bool):
            raise ValueError
        as_float = float(raw_k)
        if not as_float.is_integer():
            raise ValueError
        k = int(as_float)
    except (TypeError, ValueError):
        raise ServiceError("n_neighbors must be a whole number.", 400)
    if not 1 <= k <= config.MAX_KNN_NEIGHBORS:
        raise ServiceError(f"n_neighbors must be between 1 and {config.MAX_KNN_NEIGHBORS}.", 400)
    weights = params.get("weights", "uniform")
    if weights not in config.KNN_WEIGHTS:
        raise ServiceError(f"weights must be one of: {', '.join(config.KNN_WEIGHTS)}.", 400)
    return {"n_neighbors": k, "weights": weights}


def parse_svm_params(params):
    params = params or {}
    try:
        c = float(params.get("C", config.DEFAULT_SVM_C))
    except (TypeError, ValueError):
        raise ServiceError("C must be a number.", 400)
    if not config.MIN_SVM_C <= c <= config.MAX_SVM_C:
        raise ServiceError(f"C must be between {config.MIN_SVM_C} and {config.MAX_SVM_C:g}.", 400)
    kernel = params.get("kernel", "rbf")
    gamma = params.get("gamma", "scale")
    if kernel not in config.SVM_KERNELS or gamma not in config.SVM_GAMMAS:
        raise ServiceError("Unknown kernel or gamma.", 400)
    return {"C": c, "kernel": kernel, "gamma": gamma}


def parse_n_bins(params):
    params = params or {}
    raw = params.get("n_bins", config.DEFAULT_NB_BINS)
    try:
        if isinstance(raw, bool):
            raise ValueError
        as_float = float(raw)
        if not as_float.is_integer():
            raise ValueError
        n_bins = int(as_float)
    except (TypeError, ValueError):
        raise ServiceError("n_bins must be a whole number.", 400)
    if not config.MIN_NB_BINS <= n_bins <= config.MAX_NB_BINS:
        raise ServiceError(f"n_bins must be between {config.MIN_NB_BINS} and {config.MAX_NB_BINS}.", 400)
    return n_bins


def _algorithm_params(algorithm_id, params, X):
    """Parameter yang dipakai algoritma ini (juga yang ditampilkan di hasil)."""
    if algorithm_id == "svm":
        return parse_svm_params(params)
    if algorithm_id == "knn":
        return parse_knn_params(params)
    if algorithm_id == "categorical_nb" and not _all_integer(X):
        return {"n_bins": parse_n_bins(params)}
    return {}


def _all_integer(X):
    return all(pd.api.types.is_integer_dtype(X[c]) for c in X.columns)


# ---------- Status & akses sesi ----------

def model_statuses(dataset_id):
    """algorithm_id -> status, untuk semua algoritma dataset."""
    cfg = data_service.get_config(dataset_id)
    statuses = {}
    with _lock:
        for algo in cfg["algorithms"]:
            session = _sessions.get((dataset_id, algo["id"]))
            if session is None:
                statuses[algo["id"]] = {"state": "not_trained", "label": "Not trained"}
            else:
                statuses[algo["id"]] = {"state": "trained", "label": "Trained",
                                        "trained_at": session["bundle"]["trained_at"]}
    return statuses


def get_bundle(dataset_id, algorithm_id=None):
    algo = data_service.resolve_algorithm(data_service.get_config(dataset_id), algorithm_id)
    with _lock:
        session = _sessions.get((dataset_id, algo["id"]))
    return None if session is None else session["bundle"]


def get_result(dataset_id, algorithm_id=None):
    algo = data_service.resolve_algorithm(data_service.get_config(dataset_id), algorithm_id)
    with _lock:
        session = _sessions.get((dataset_id, algo["id"]))
    return None if session is None else session["result"]


# ---------- Training ----------

def _round_list(values, digits=4):
    return [round(float(v), digits) for v in values]


def _build_model(algorithm_id, algo_params, X_all):
    if algorithm_id == "linear_regression":
        return LinearRegression()
    if algorithm_id == "knn":
        return Pipeline([("scale", StandardScaler()),
                         ("knn", KNeighborsClassifier(**algo_params))])
    if algorithm_id == "svm":
        return Pipeline([("scale", StandardScaler()), ("svm", SVC(**algo_params))])
    if algorithm_id == "gaussian_nb":
        return GaussianNB()
    if algorithm_id == "categorical_nb":
        n_features = X_all.shape[1]
        if "n_bins" in algo_params:  # fitur kontinu -> diskretisasi (di-fit hanya pada data training)
            n_bins = algo_params["n_bins"]
            return Pipeline([
                ("bins", KBinsDiscretizer(n_bins=n_bins, encode="ordinal", strategy="uniform")),
                ("nb", CategoricalNB(min_categories=np.full(n_features, n_bins))),
            ])
        categories = int(X_all.to_numpy().max()) + 1
        return CategoricalNB(min_categories=np.full(n_features, categories))
    raise ServiceError(f"Algorithm '{algorithm_id}' is not implemented.", 501)


def train(dataset_id, algorithm_id, train_size, random_state, params=None):
    cfg = data_service.get_config(dataset_id)
    algo = data_service.resolve_algorithm(cfg, algorithm_id)
    if cfg["task"] == "clustering":  # tanpa split dan random state
        return _train_clustering(cfg, dataset_id, algo, params)
    train_size, random_state = parse_params(train_size, random_state)

    df = data_service.load_dataframe(dataset_id)
    features = data_service.feature_keys(cfg)
    target = cfg["target"]
    info = data_service.column_info(cfg)
    is_classification = cfg["task"] == "classification"

    non_numeric = [c for c in features if not pd.api.types.is_numeric_dtype(df[c])]
    if not is_classification and not pd.api.types.is_numeric_dtype(df[target]):
        non_numeric.append(target)
    if non_numeric:
        raise ServiceError(f"{algo['name']} needs numeric columns, but these are not numeric: "
                           f"{', '.join(non_numeric)}.", 422)

    rows_before = len(df)
    df = df.dropna(subset=features + [target])
    rows_dropped = rows_before - len(df)
    if len(df) < 20:
        raise ServiceError("Too few valid rows to train a model.", 422)

    X, y = df[features], df[target]
    algo_params = _algorithm_params(algo["id"], params, X)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, train_size=train_size, random_state=random_state,
        stratify=y if is_classification else None)
    if algo_params.get("n_neighbors", 0) > len(X_train):
        raise ServiceError(f"n_neighbors ({algo_params['n_neighbors']}) is larger than the number of "
                           f"training rows ({len(X_train)}).", 400)

    model = _build_model(algo["id"], algo_params, X).fit(X_train, y_train)
    y_pred = model.predict(X_test)

    trained_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    result = {
        "status": "success",
        "dataset": dataset_id,
        "task": cfg["task"],
        "algorithm_id": algo["id"],
        "algorithm": algo["name"],
        "params": algo_params,
        "train_size": train_size,
        "random_state": random_state,
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "rows_dropped_missing": int(rows_dropped),
        "trained_at": trained_at,
        "target": {"label": info[target]["label"], "unit": info[target]["unit"]},
        "model": {"state": "trained", "label": "Trained", "trained_at": trained_at},
    }
    bundle = {
        "model": model,
        "dataset": dataset_id,
        "algorithm_id": algo["id"],
        "features": features,  # urutan fitur saat training
        "target": target,
        "train_ranges": {c: (float(X_train[c].min()), float(X_train[c].max())) for c in features},
        "train_size": train_size,
        "random_state": random_state,
        "params": algo_params,
        "trained_at": trained_at,
    }

    if is_classification:
        _evaluate_classification(cfg, model, y, y_test, y_pred, result, bundle)
    else:
        _evaluate_regression(cfg, model, df, features, target, info, y, y_test, y_pred, result)

    try:
        config.MODEL_DIR.mkdir(exist_ok=True)
        joblib.dump(bundle, config.MODEL_DIR / f"{dataset_id}_{algo['id']}.joblib")
    except OSError as exc:
        raise ServiceError(f"The model was trained but could not be saved to models/: {exc}", 500)

    with _lock:
        _sessions[(dataset_id, algo["id"])] = {"bundle": bundle, "result": result}
    return result


def _train_clustering(cfg, dataset_id, algo, params):
    bundle, result = clustering_service.train(
        data_service.load_dataframe(dataset_id), data_service.feature_keys(cfg),
        data_service.column_info(cfg), params)
    result.update({"dataset": dataset_id, "task": "clustering", "algorithm_id": algo["id"], "algorithm": algo["name"]})
    try:
        config.MODEL_DIR.mkdir(exist_ok=True)
        joblib.dump(bundle, config.MODEL_DIR / f"{dataset_id}_{algo['id']}.joblib")
    except OSError as exc:
        raise ServiceError(f"The model was trained but could not be saved to models/: {exc}", 500)
    with _lock:
        _sessions[(dataset_id, algo["id"])] = {"bundle": bundle, "result": result}
    return result


def _evaluate_regression(cfg, model, df, features, target, info, y, y_test, y_pred, result):
    mse = float(mean_squared_error(y_test, y_pred))
    residuals = y_test.to_numpy() - y_pred
    corr = df[features + [target]].corr()
    charts = {
        "actual_vs_predicted": {"actual": _round_list(y_test), "predicted": _round_list(y_pred)},
        "residuals": {"predicted": _round_list(y_pred), "residual": _round_list(residuals)},
        "correlation": {
            "labels": [info[c]["label"] for c in features + [target]],
            "matrix": [[None if pd.isna(v) else round(float(v), 4) for v in row] for row in corr.to_numpy()],
        },
    }
    result.update({
        "metrics": {
            "mae": float(mean_absolute_error(y_test, y_pred)),
            "mse": mse,
            "rmse": float(np.sqrt(mse)),
            "r2": float(r2_score(y_test, y_pred)),
        },
        "intercept": float(model.intercept_),
        "coefficients": [{"key": c, "label": info[c]["label"], "unit": info[c]["unit"], "value": float(v)}
                         for c, v in zip(features, model.coef_)],
        "charts": charts,
        "images": visualization_service.render_regression_charts(
            charts, info[target]["label"], info[target]["unit"], charts["correlation"]["labels"], y.to_numpy()),
    })


def _evaluate_classification(cfg, model, y, y_test, y_pred, result, bundle):
    classes = [c.item() if hasattr(c, "item") else c for c in model.classes_]
    names = [data_service.class_display(cfg, c) for c in classes]
    precision, recall, f1, support = precision_recall_fscore_support(
        y_test, y_pred, labels=classes, zero_division=0)
    macro = precision_recall_fscore_support(y_test, y_pred, labels=classes, average="macro", zero_division=0)
    matrix = confusion_matrix(y_test, y_pred, labels=classes)
    counts = y.value_counts().reindex(classes)

    per_class = [{"label": str(c), "name": n, "precision": float(p), "recall": float(r),
                  "f1": float(f), "support": int(s)}
                 for c, n, p, r, f, s in zip(classes, names, precision, recall, f1, support)]
    charts = {
        "confusion_matrix": {"labels": names, "matrix": matrix.tolist()},
        "class_distribution": {"labels": names, "counts": [int(v) for v in counts]},
        "per_class_metrics": per_class,
    }
    bundle["classes"] = classes
    bundle["class_names"] = names
    result.update({
        "metrics": {
            "accuracy": float(accuracy_score(y_test, y_pred)),
            "precision": float(macro[0]),
            "recall": float(macro[1]),
            "f1": float(macro[2]),
        },
        "classes": names,
        "per_class": per_class,
        "charts": charts,
        "images": visualization_service.render_classification_charts(charts, result["target"]["label"]),
    })


# ---------- Perbandingan algoritma ----------

COMPARE_METRICS = ("accuracy", "precision", "recall", "f1")
DEFAULT_COMPARE = ("gaussian_nb", "categorical_nb")


def get_comparison(dataset_id):
    data_service.get_config(dataset_id)
    with _lock:
        return _comparisons.get(dataset_id)


def compare(dataset_id, algorithm_ids, train_size, random_state, params=None):
    """Latih beberapa algoritma dengan split yang SAMA (train_size, random_state, stratified)
    lalu susun perbandingan metrik pada data test yang sama."""
    cfg = data_service.get_config(dataset_id)
    if cfg["task"] != "classification":
        raise ServiceError("Comparison is only available for classification datasets.", 400)
    ids = list(algorithm_ids) if algorithm_ids else list(DEFAULT_COMPARE)
    if len(ids) < 2 or len(set(ids)) != len(ids):
        raise ServiceError("Choose at least two different algorithms to compare.", 400)
    algos = [data_service.resolve_algorithm(cfg, a) for a in ids]

    results = [train(dataset_id, a["id"], train_size, random_state, params) for a in algos]
    best = {}
    for metric in COMPARE_METRICS:
        top = max(r["metrics"][metric] for r in results)
        best[metric] = [r["algorithm_id"] for r in results if math.isclose(r["metrics"][metric], top, abs_tol=1e-12)]

    comparison = {
        "status": "success",
        "dataset": dataset_id,
        "trained_at": results[0]["trained_at"],
        "train_size": results[0]["train_size"],
        "random_state": results[0]["random_state"],
        "train_rows": results[0]["train_rows"],
        "test_rows": results[0]["test_rows"],
        "algorithms": [{"id": r["algorithm_id"], "name": r["algorithm"], "params": r["params"],
                        "metrics": r["metrics"], "per_class": r["per_class"]} for r in results],
        "best": best,
    }
    comparison["images"] = visualization_service.render_comparison_charts(comparison["algorithms"])
    with _lock:
        _comparisons[dataset_id] = comparison
    return {**comparison, "results": results}
