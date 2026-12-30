"""Prediksi menggunakan model yang sudah dilatih. Tidak pernah memakai nilai buatan."""
import math

import pandas as pd

from services import clustering_service, data_service, training_service
from services.errors import ServiceError


def _to_number(label, raw):
    if raw is None or isinstance(raw, bool) or (isinstance(raw, str) and not raw.strip()):
        raise ServiceError(f"{label} is required.", 400)
    try:
        value = float(raw)
    except (TypeError, ValueError):
        raise ServiceError(f"{label} must be a number.", 400)
    if not math.isfinite(value):
        raise ServiceError(f"{label} must be a finite number.", 400)
    return value


def _validated_row(cfg, bundle, values, dataset_id):
    """Validasi semua input dan kembalikan (row, warnings) dengan urutan fitur saat training."""
    if not isinstance(values, dict):
        raise ServiceError("values must be an object of feature names and numbers.", 400)
    features = bundle["features"]
    info = data_service.column_info(cfg)
    unknown = sorted(set(values) - set(features))
    if unknown:
        raise ServiceError(f"Unknown inputs: {', '.join(unknown)}.", 400)
    missing = [info[f]["label"] for f in features if f not in values]
    if missing:
        raise ServiceError(f"Missing inputs: {', '.join(missing)}.", 400)

    specs = {s["key"]: s for s in data_service.feature_specs(dataset_id)}
    row, warnings = {}, []
    for key in features:
        label, unit = info[key]["label"], info[key]["unit"]
        value = _to_number(label, values[key])
        if cfg.get("non_negative_inputs") and value < 0:
            raise ServiceError(f"{label} cannot be negative.", 400)
        if specs[key]["integer"] and not value.is_integer():
            raise ServiceError(f"{label} must be a whole number.", 400)
        if cfg.get("strict_range") and not specs[key]["min"] <= value <= specs[key]["max"]:
            raise ServiceError(f"{label} must be between {specs[key]['min']:g} and {specs[key]['max']:g}.", 400)
        low, high = bundle["train_ranges"][key]
        if value < low or value > high:
            suffix = f" {unit}" if unit else ""
            warnings.append(f"{label} ({value:g}{suffix}) is outside the training range "
                            f"{low:g}–{high:g}{suffix}; the estimate is an extrapolation.")
        row[key] = int(value) if specs[key]["integer"] else value
    return row, warnings


def predict(dataset_id, algorithm_id, values):
    cfg = data_service.get_config(dataset_id)
    algo = data_service.resolve_algorithm(cfg, algorithm_id)
    bundle = training_service.get_bundle(dataset_id, algo["id"])
    if bundle is None:
        raise ServiceError(f"The {algo['name']} model has not been trained yet. "
                           "Train it first, then run a prediction.", 409)

    row, warnings = _validated_row(cfg, bundle, values, dataset_id)
    # DataFrame dengan nama kolom dan urutan yang sama seperti saat training.
    frame = pd.DataFrame([row], columns=bundle["features"])
    if cfg["task"] == "clustering":
        label, distance = clustering_service.assign(bundle, frame)
        return {"status": "success", "dataset": dataset_id, "algorithm_id": algo["id"], "task": "clustering",
                "prediction": label, "prediction_name": "Noise" if label == -1 else f"Cluster {label}",
                "distance": distance, "eps": bundle["params"]["eps"], "warnings": warnings, "inputs": row}
    model = bundle["model"]
    info = data_service.column_info(cfg)
    target = bundle["target"]
    response = {"status": "success", "dataset": dataset_id, "algorithm_id": algo["id"],
                "algorithm": algo["name"], "task": cfg["task"],
                "target_label": info[target]["label"], "unit": info[target]["unit"],
                "warnings": warnings, "inputs": row}

    if cfg["task"] == "classification":
        label = model.predict(frame)[0]
        label = label.item() if hasattr(label, "item") else label
        probabilities = model.predict_proba(frame)[0] if hasattr(model, "predict_proba") else []  # SVM: tanpa probabilitas
        response.update({
            "prediction": str(label),
            "prediction_name": data_service.class_display(cfg, label),
            "probabilities": [{"label": str(c), "name": n, "probability": float(p)}
                              for c, n, p in zip(bundle["classes"], bundle["class_names"], probabilities)],
        })
        return response

    prediction = float(model.predict(frame)[0])
    if prediction < 0:
        warnings.append(f"The model returned a negative {info[bundle['target']]['label'].lower()}, which is not "
                        "possible. These inputs are probably outside the range where a linear model is reliable.")
    response["prediction"] = prediction
    return response
