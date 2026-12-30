"""Membaca dataset asli dan menyusun metadata/preview. Tidak pernah menulis ke file data."""
import json
import threading

import pandas as pd

import config
from services.errors import ServiceError

_cache = {}
_lock = threading.Lock()


def get_config(dataset_id):
    cfg = config.DATASETS.get(dataset_id)
    if cfg is None:
        raise ServiceError(f"Unknown dataset '{dataset_id}'.", 404)
    return cfg


def resolve_algorithm(cfg, algorithm_id):
    """Mengembalikan dict algoritma; default = algoritma pertama dataset."""
    if not cfg["algorithms"]:
        raise ServiceError(cfg["pending_message"], 501)
    if algorithm_id is None:
        return cfg["algorithms"][0]
    for algo in cfg["algorithms"]:
        if algo["id"] == algorithm_id:
            return algo
    options = ", ".join(a["id"] for a in cfg["algorithms"])
    raise ServiceError(f"Unknown algorithm '{algorithm_id}' for this dataset. Available: {options}.", 400)


def class_display(cfg, label):
    """Nama kelas untuk UI, mis. 'L' -> 'Left (L)'."""
    name = cfg.get("class_names", {}).get(label)
    return f"{name} ({label})" if name else str(label)


def feature_keys(cfg):
    skip = set(cfg["identifiers"]) | {cfg["target"]}
    return [key for _, key, _, _ in cfg["columns"] if key not in skip]


def column_info(cfg):
    """key -> {label, unit, role}"""
    info = {}
    for _, key, label, unit in cfg["columns"]:
        if key == cfg["target"]:
            role = "target"
        elif key in cfg["identifiers"]:
            role = "identifier"
        else:
            role = "feature"
        info[key] = {"label": label, "unit": unit, "role": role}
    return info


def _read(cfg):
    path = config.DATASET_DIR / cfg["file"]
    if not path.exists():
        raise ServiceError(f"Dataset file '{cfg['file']}' was not found in the datasets/ folder.", 404)
    try:
        if path.suffix.lower() in (".xls", ".xlsx"):
            df = pd.read_excel(path, **cfg["reader"])
        else:
            df = pd.read_csv(path, **cfg["reader"])
    except ImportError as exc:
        raise ServiceError(f"A package needed to read '{cfg['file']}' is missing: {exc}. "
                           "Run: pip install -r requirements.txt", 500)
    except Exception as exc:  # noqa: BLE001 - pesan dibersihkan untuk pengguna
        raise ServiceError(f"Could not read '{cfg['file']}': {exc}", 500)

    df.columns = [" ".join(str(c).split()) for c in df.columns]
    sources = [c[0] for c in cfg["columns"]]
    missing = [c for c in sources if c not in df.columns]
    if missing:
        raise ServiceError(f"'{cfg['file']}' does not contain the expected columns: {', '.join(missing)}.", 500)
    rename = {src: key for src, key, _, _ in cfg["columns"]}
    return df[sources].rename(columns=rename)


def load_dataframe(dataset_id):
    """Salinan DataFrame dataset (data di disk tidak diubah)."""
    cfg = get_config(dataset_id)
    with _lock:
        if dataset_id not in _cache:
            df = _read(cfg)
            if cfg.get("drop_duplicates"):
                df = df.drop_duplicates().reset_index(drop=True)
            _cache[dataset_id] = df
        return _cache[dataset_id].copy()


def feature_specs(dataset_id, df=None):
    """Rentang nilai tiap fitur numerik, dihitung dari data asli (untuk form prediksi)."""
    cfg = get_config(dataset_id)
    df = load_dataframe(dataset_id) if df is None else df
    info = column_info(cfg)
    specs = []
    for key in feature_keys(cfg):
        col = df[key]
        if not pd.api.types.is_numeric_dtype(col):
            continue
        specs.append({
            "key": key,
            "label": info[key]["label"],
            "unit": info[key]["unit"],
            "min": float(col.min()),
            "max": float(col.max()),
            "median": float(col.median()),
            "integer": bool(pd.api.types.is_integer_dtype(col)),
        })
    return specs


def dataset_summary(dataset_id):
    cfg = get_config(dataset_id)
    entry = {
        "id": dataset_id,
        "name": cfg["name"],
        "task": cfg["task"],
        "description": cfg["description"],
        "file": cfg["file"],
        "target": cfg["target"],
        "target_label": column_info(cfg).get(cfg["target"], {}).get("label"),
        "target_unit": column_info(cfg).get(cfg["target"], {}).get("unit"),
        "trainable": bool(cfg["algorithms"]),
        "algorithms": cfg["algorithms"],
        "pending_message": cfg["pending_message"],
        "non_negative_inputs": cfg.get("non_negative_inputs", False),
        "strict_range": cfg.get("strict_range", False),
    }
    try:
        df = load_dataframe(dataset_id)
    except ServiceError as exc:
        entry.update({"load_error": exc.message, "rows": None, "feature_count": None,
                      "features": [], "columns": []})
        return entry
    info = column_info(cfg)
    entry.update({
        "load_error": None,
        "rows": int(len(df)),
        "feature_count": len(feature_keys(cfg)),
        "features": feature_specs(dataset_id, df),
        "columns": [{"key": k, "label": v["label"], "unit": v["unit"], "role": v["role"]}
                    for k, v in info.items()],
    })
    return entry


def list_datasets():
    return [dataset_summary(dataset_id) for dataset_id in config.DATASETS]


def dataset_preview(dataset_id):
    cfg = get_config(dataset_id)
    df = load_dataframe(dataset_id)
    info = column_info(cfg)
    numeric = df.select_dtypes(include="number")
    categorical = df.select_dtypes(exclude="number")
    return {
        "dataset": dataset_id,
        "row_count": int(len(df)),
        "column_count": int(df.shape[1]),
        "columns": [{
            "key": key, "label": info[key]["label"], "unit": info[key]["unit"],
            "role": info[key]["role"], "dtype": str(df[key].dtype),
            "missing": int(df[key].isna().sum()),
        } for key in df.columns],
        "total_missing": int(df.isna().sum().sum()),
        "sample_rows": json.loads(df.head(config.PREVIEW_ROWS).to_json(orient="records")),
        "statistics": json.loads(numeric.describe().T.to_json(orient="index")),
        "categorical": {col: {str(k): int(v) for k, v in df[col].value_counts().items()}
                        for col in categorical.columns},
    }
