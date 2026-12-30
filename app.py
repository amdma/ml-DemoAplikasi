"""ML Playground - entry point Flask. Jalankan dengan: python app.py"""
import os

from flask import Flask, jsonify, render_template, request
from werkzeug.exceptions import HTTPException

import config
from services import data_service, prediction_service, training_service
from services.errors import ServiceError

app = Flask(__name__)
app.json.sort_keys = False


def _error(message, status):
    return jsonify({"status": "error", "message": message}), status


def _json_body():
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        raise ServiceError("Request body must be a JSON object.", 400)
    return body


@app.get("/")
def index():
    return render_template("index.html", config={
        "default_train_size": config.DEFAULT_TRAIN_SIZE,
        "min_train_size": config.MIN_TRAIN_SIZE,
        "max_train_size": config.MAX_TRAIN_SIZE,
        "default_random_state": config.DEFAULT_RANDOM_STATE,
        "default_knn_neighbors": config.DEFAULT_KNN_NEIGHBORS,
        "max_knn_neighbors": config.MAX_KNN_NEIGHBORS,
        "knn_weights": list(config.KNN_WEIGHTS),
        "default_svm_c": config.DEFAULT_SVM_C,
        "min_svm_c": config.MIN_SVM_C,
        "max_svm_c": config.MAX_SVM_C,
        "svm_kernels": config.SVM_KERNELS,
        "svm_gammas": config.SVM_GAMMAS,
        "default_eps": config.DEFAULT_EPS,
        "max_eps": config.MAX_EPS,
        "default_min_samples": config.DEFAULT_MIN_SAMPLES,
        "max_min_samples": config.MAX_MIN_SAMPLES,
        "default_nb_bins": config.DEFAULT_NB_BINS,
        "min_nb_bins": config.MIN_NB_BINS,
        "max_nb_bins": config.MAX_NB_BINS,
    })


@app.get("/detail")
def detail():
    return render_template("detail.html")


@app.get("/api/datasets")
def api_datasets():
    datasets = data_service.list_datasets()
    for entry in datasets:
        entry["models"] = training_service.model_statuses(entry["id"])
    return jsonify({"datasets": datasets})


@app.get("/api/datasets/<dataset_id>/preview")
def api_preview(dataset_id):
    return jsonify(data_service.dataset_preview(dataset_id))


@app.get("/api/datasets/<dataset_id>/results")
def api_results(dataset_id):
    """Hasil training terakhir pada sesi ini (null jika belum dilatih). Query: ?algorithm=<id>"""
    data_service.get_config(dataset_id)
    return jsonify({"result": training_service.get_result(dataset_id, request.args.get("algorithm"))})


@app.post("/api/train")
def api_train():
    body = _json_body()
    dataset_id = body.get("dataset")
    if not isinstance(dataset_id, str):
        raise ServiceError("dataset is required.", 400)
    return jsonify(training_service.train(
        dataset_id,
        body.get("algorithm"),
        body.get("train_size", config.DEFAULT_TRAIN_SIZE),
        body.get("random_state", config.DEFAULT_RANDOM_STATE),
        body.get("params")))


@app.get("/api/datasets/<dataset_id>/comparison")
def api_comparison(dataset_id):
    """Perbandingan algoritma terakhir pada sesi ini (null jika belum ada)."""
    return jsonify({"comparison": training_service.get_comparison(dataset_id)})


@app.post("/api/compare")
def api_compare():
    body = _json_body()
    dataset_id = body.get("dataset")
    if not isinstance(dataset_id, str):
        raise ServiceError("dataset is required.", 400)
    algorithms = body.get("algorithms")
    if algorithms is not None and not isinstance(algorithms, list):
        raise ServiceError("algorithms must be a list of algorithm ids.", 400)
    return jsonify(training_service.compare(
        dataset_id,
        algorithms,
        body.get("train_size", config.DEFAULT_TRAIN_SIZE),
        body.get("random_state", config.DEFAULT_RANDOM_STATE),
        body.get("params")))


@app.post("/api/predict")
def api_predict():
    body = _json_body()
    dataset_id = body.get("dataset")
    if not isinstance(dataset_id, str):
        raise ServiceError("dataset is required.", 400)
    return jsonify(prediction_service.predict(dataset_id, body.get("algorithm"), body.get("values")))


@app.errorhandler(ServiceError)
def handle_service_error(exc):
    return _error(exc.message, exc.status)


@app.errorhandler(HTTPException)
def handle_http_error(exc):
    return _error(exc.description, exc.code)


@app.errorhandler(Exception)
def handle_unexpected(exc):
    app.logger.exception("Unexpected error")  # detail hanya di terminal server
    return _error("Unexpected server error. Check the terminal running the server for details.", 500)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    # print(f"ML Playground running at http://127.0.0.1:{port}")
    # app.run(host="127.0.0.1", port=port, debug=False)
    app.run(host="0.0.0.0", port=port)
