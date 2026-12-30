"""DBSCAN untuk data RFM: log1p -> StandardScaler -> DBSCAN (sama seperti notebook)."""
import math
from datetime import datetime, timezone

import numpy as np
from sklearn.cluster import DBSCAN
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

import config
from services import visualization_service
from services.errors import ServiceError


def parse_params(params):
    params = params or {}
    if not isinstance(params, dict):
        raise ServiceError("params must be an object.", 400)
    try:
        eps = float(params.get("eps", config.DEFAULT_EPS))
        raw = float(params.get("min_samples", config.DEFAULT_MIN_SAMPLES))
    except (TypeError, ValueError):
        raise ServiceError("eps and min_samples must be numbers.", 400)
    if not (math.isfinite(eps) and 0 < eps <= config.MAX_EPS):
        raise ServiceError(f"eps must be greater than 0 and at most {config.MAX_EPS}.", 400)
    if not (raw.is_integer() and 2 <= raw <= config.MAX_MIN_SAMPLES):
        raise ServiceError(f"min_samples must be a whole number from 2 to {config.MAX_MIN_SAMPLES}.", 400)
    return {"eps": eps, "min_samples": int(raw)}


def train(df, features, info, params):
    params = parse_params(params)
    data = df.dropna(subset=features)
    scaler = StandardScaler()
    X = scaler.fit_transform(np.log1p(data[features]))
    model = DBSCAN(**params).fit(X)
    labels = model.labels_
    mask = labels != -1
    clusters = sorted(int(c) for c in set(labels[mask]))
    silhouette = None
    if 2 <= len(clusters) < mask.sum():
        silhouette = float(silhouette_score(X[mask], labels[mask]))

    summary = []
    for c in clusters + ([-1] if (~mask).any() else []):
        part = data[labels == c]
        summary.append({"cluster": c, "name": "Noise" if c == -1 else f"Cluster {c}", "size": int(len(part)),
                        "medians": [float(part[f].median()) for f in features]})

    k = params["min_samples"]
    distances, _ = NearestNeighbors(n_neighbors=k).fit(X).kneighbors(X)
    trained_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    result = {
        "status": "success",
        "params": params,
        "train_rows": int(len(data)),
        "trained_at": trained_at,
        "metrics": {"clusters": len(clusters), "noise": int((~mask).sum()), "silhouette": silhouette},
        "feature_labels": [info[f]["label"] for f in features],
        "summary": summary,
        "images": visualization_service.render_clustering_charts(
            data, labels, np.sort(distances[:, -1])[::-1], params),
        "model": {"state": "trained", "label": "Trained", "trained_at": trained_at},
    }
    core = model.core_sample_indices_
    bundle = {
        "scaler": scaler, "core_points": X[core], "core_labels": labels[core], "features": features,
        "train_ranges": {f: (float(data[f].min()), float(data[f].max())) for f in features},
        "params": params, "trained_at": trained_at,
    }
    return bundle, result


def assign(bundle, frame):
    """DBSCAN tidak punya predict(): ikut cluster core point terdekat jika jaraknya <= eps."""
    point = bundle["scaler"].transform(np.log1p(frame))[0]
    core = bundle["core_points"]
    if not len(core):
        return -1, None
    distances = np.linalg.norm(core - point, axis=1)
    i = int(distances.argmin())
    label = int(bundle["core_labels"][i]) if distances[i] <= bundle["params"]["eps"] else -1
    return label, float(distances[i])
