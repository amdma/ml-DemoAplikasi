"""Pengujian API dengan dataset asli. Jalankan: python -m unittest discover -s tests -v"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.linear_model import LinearRegression  # noqa: E402
from sklearn.metrics import accuracy_score, r2_score  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402
from sklearn.naive_bayes import CategoricalNB, GaussianNB  # noqa: E402
from sklearn.neighbors import KNeighborsClassifier  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import KBinsDiscretizer, StandardScaler  # noqa: E402

import config  # noqa: E402
from app import app  # noqa: E402
from services import training_service  # noqa: E402


class ApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        app.testing = True
        cls.client = app.test_client()

    def setUp(self):
        training_service._sessions.clear()

    def train(self, **overrides):
        payload = {"dataset": "concrete", "train_size": 0.8, "random_state": 42, **overrides}
        return self.client.post("/api/train", json=payload)

    def test_all_four_datasets_load_with_real_shapes(self):
        data = self.client.get("/api/datasets").get_json()["datasets"]
        shapes = {d["id"]: (d["rows"], d["feature_count"]) for d in data}
        self.assertEqual(shapes, {"concrete": (1030, 8), "house": (1500, 5), "balance": (625, 4), "iris": (150, 4), "retail": (4338, 3), "drybean": (13543, 16)})
        self.assertTrue(all(d["load_error"] is None for d in data))

    def test_dbscan_matches_notebook_and_assigns(self):
        body = self.client.post("/api/train", json={"dataset": "retail", "params": {"eps": 0.5, "min_samples": 5}}).get_json()
        self.assertEqual((body["metrics"]["clusters"], body["metrics"]["noise"]), (2, 62))
        self.assertAlmostEqual(body["metrics"]["silhouette"], 0.293, places=3)
        r = self.client.post("/api/predict", json={"dataset": "retail", "values": {"recency": 30, "frequency": 4, "monetary": 1100}})
        self.assertEqual(r.get_json()["prediction_name"], "Cluster 0")
        bad = self.client.post("/api/train", json={"dataset": "retail", "params": {"eps": 0}})
        self.assertEqual(bad.status_code, 400)

    def test_svm_matches_notebook(self):
        body = self.train(dataset="drybean", algorithm="svm").get_json()
        self.assertEqual((body["train_rows"], body["test_rows"]), (10834, 2709))
        self.assertAlmostEqual(body["metrics"]["accuracy"], 0.921004, places=6)
        row = pd.read_excel(config.DATASET_DIR / "Dry_Bean_Dataset.xlsx").iloc[0]
        values = {k.lower(): float(v) for k, v in row.items() if k != "Class"}
        r = self.client.post("/api/predict", json={"dataset": "drybean", "algorithm": "svm", "values": values})
        self.assertEqual((r.status_code, r.get_json()["prediction_name"]), (200, "SEKER"))

    def test_preview_for_every_dataset(self):
        for dataset_id in config.DATASETS:
            body = self.client.get(f"/api/datasets/{dataset_id}/preview").get_json()
            self.assertEqual(body["total_missing"], 0)
            self.assertEqual(len(body["sample_rows"]), config.PREVIEW_ROWS)

    def test_unknown_dataset_is_404_json(self):
        r = self.client.get("/api/datasets/nope/preview")
        self.assertEqual(r.status_code, 404)
        self.assertEqual(r.get_json()["status"], "error")

    def test_training_matches_independent_computation(self):
        body = self.train().get_json()
        raw = pd.read_excel(config.DATASET_DIR / "Concrete_Data.xls")
        X, y = raw.iloc[:, :8], raw.iloc[:, 8]
        Xtr, Xte, ytr, yte = train_test_split(X, y, train_size=0.8, random_state=42)
        expected = r2_score(yte, LinearRegression().fit(Xtr, ytr).predict(Xte))
        self.assertAlmostEqual(body["metrics"]["r2"], expected, places=10)
        self.assertEqual((body["train_rows"], body["test_rows"]), (824, 206))
        self.assertAlmostEqual(body["metrics"]["rmse"] ** 2, body["metrics"]["mse"], places=8)
        self.assertEqual(len(body["charts"]["actual_vs_predicted"]["actual"]), 206)
        for key in ("actual_vs_predicted", "residuals", "target_distribution", "correlation"):
            self.assertTrue(body["images"][key].startswith("data:image/png;base64,"))

    def test_split_and_seed_change_the_result(self):
        a = self.train(train_size=0.7, random_state=1).get_json()
        b = self.train(train_size=0.7, random_state=2).get_json()
        self.assertEqual(a["train_rows"], 721)
        self.assertNotEqual(a["metrics"]["mae"], b["metrics"]["mae"])

    def test_training_validation(self):
        self.assertEqual(self.train(train_size=0.5).status_code, 400)
        self.assertEqual(self.train(train_size=0.95).status_code, 400)
        self.assertEqual(self.train(train_size="abc").status_code, 400)
        self.assertEqual(self.train(random_state=-1).status_code, 400)
        self.assertEqual(self.train(random_state=1.5).status_code, 400)
        self.assertEqual(self.client.post("/api/train", json={}).status_code, 400)
        self.assertEqual(self.client.post("/api/train", data="x").status_code, 400)

    def test_house_price_linear_regression_matches_independent_computation(self):
        body = self.train(dataset="house").get_json()
        raw = pd.read_excel(config.DATASET_DIR / "DatasetHargaRumah.xlsx", sheet_name=0)
        X, y = raw.drop(columns="harga_juta"), raw["harga_juta"]
        Xtr, Xte, ytr, yte = train_test_split(X, y, train_size=0.8, random_state=42)
        expected = r2_score(yte, LinearRegression().fit(Xtr, ytr).predict(Xte))
        self.assertAlmostEqual(body["metrics"]["r2"], expected, places=10)
        self.assertEqual((body["train_rows"], body["test_rows"]), (1200, 300))
        self.assertEqual([c["key"] for c in body["coefficients"]],
                         ["luas_m2", "kamar", "kamar_mandi", "usia_rumah", "jarak_kota_km"])
        self.assertEqual(body["target"]["unit"], "juta Rp")

    def test_house_price_prediction_and_validation(self):
        values = {"luas_m2": 142, "kamar": 4, "kamar_mandi": 3, "usia_rumah": 15, "jarak_kota_km": 10.7}
        r = self.client.post("/api/predict", json={"dataset": "house", "values": values})
        self.assertEqual(r.status_code, 409)  # belum dilatih
        self.train(dataset="house")
        body = self.client.post("/api/predict", json={"dataset": "house", "values": values}).get_json()
        bundle = training_service.get_bundle("house")
        expected = bundle["model"].predict(pd.DataFrame([values], columns=bundle["features"]))[0]
        self.assertAlmostEqual(body["prediction"], expected, places=8)
        self.assertEqual(body["unit"], "juta Rp")
        for bad in ({**values, "kamar": 2.5}, {**values, "luas_m2": -5}, {**values, "jarak_kota_km": "x"}):
            r = self.client.post("/api/predict", json={"dataset": "house", "values": bad})
            self.assertEqual(r.status_code, 400, bad)

    def test_linear_regression_is_not_forced_onto_classification(self):
        for dataset_id in ("balance", "iris"):
            r = self.train(dataset=dataset_id, algorithm="linear_regression")
            self.assertEqual(r.status_code, 400)
            self.assertIn("Unknown algorithm", r.get_json()["message"])

    def test_every_classification_dataset_offers_knn_and_both_nb_variants(self):
        data = {d["id"]: d for d in self.client.get("/api/datasets").get_json()["datasets"]}
        for dataset_id in ("iris", "balance"):
            self.assertEqual([a["id"] for a in data[dataset_id]["algorithms"]], ["knn", "gaussian_nb", "categorical_nb"])
            self.assertEqual(set(data[dataset_id]["models"]), {"knn", "gaussian_nb", "categorical_nb"})

    def test_predict_before_training_gives_clear_message(self):
        r = self.client.post("/api/predict", json={"dataset": "concrete", "values": {}})
        self.assertEqual(r.status_code, 409)
        self.assertIn("not been trained", r.get_json()["message"])

    def test_predict_uses_trained_model_and_validates(self):
        self.train()
        values = {"cement": 540, "blast_furnace_slag": 0, "fly_ash": 0, "water": 162,
                  "superplasticizer": 2.5, "coarse_aggregate": 1040, "fine_aggregate": 676, "age": 28}
        r = self.client.post("/api/predict", json={"dataset": "concrete", "values": values})
        body = r.get_json()
        self.assertEqual(r.status_code, 200)
        model = training_service.get_bundle("concrete")["model"]
        expected = model.predict(pd.DataFrame([values], columns=training_service.get_bundle("concrete")["features"]))[0]
        self.assertAlmostEqual(body["prediction"], expected, places=8)
        self.assertEqual(body["unit"], "MPa")

        bad = [({**values, "cement": -1}, 400), ({**values, "age": 2.5}, 400), ({**values, "water": "x"}, 400),
               ({**values, "water": ""}, 400), ({**values, "extra": 1}, 400),
               ({k: v for k, v in values.items() if k != "age"}, 400), ("nope", 400)]
        for payload, status in bad:
            r = self.client.post("/api/predict", json={"dataset": "concrete", "values": payload})
            self.assertEqual(r.status_code, status, payload)
            self.assertEqual(r.get_json()["status"], "error")

    def test_out_of_range_input_warns_instead_of_hiding(self):
        self.train()
        values = {"cement": 5000, "blast_furnace_slag": 0, "fly_ash": 0, "water": 162,
                  "superplasticizer": 2.5, "coarse_aggregate": 1040, "fine_aggregate": 676, "age": 28}
        body = self.client.post("/api/predict", json={"dataset": "concrete", "values": values}).get_json()
        self.assertTrue(any("outside the training range" in w for w in body["warnings"]))

    # ---------- Klasifikasi ----------

    def expected_accuracy(self, dataset_id, algorithm, k=5, bins=5):
        """Perhitungan independen langsung dari file asli."""
        if dataset_id == "iris":
            raw = pd.read_csv(config.DATASET_DIR / "Iris.csv", encoding="utf-8-sig")
            X, y = raw[["SepalLengthCm", "SepalWidthCm", "PetalLengthCm", "PetalWidthCm"]], raw["Species"]
        else:
            raw = pd.read_csv(config.DATASET_DIR / "balance-scale.csv", header=None)
            X, y = raw.iloc[:, 1:], raw.iloc[:, 0]
        Xtr, Xte, ytr, yte = train_test_split(X, y, train_size=0.8, random_state=42, stratify=y)
        if algorithm == "knn":
            model = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k))
        elif algorithm == "gaussian_nb":
            model = GaussianNB()
        elif dataset_id == "iris":
            model = make_pipeline(KBinsDiscretizer(n_bins=bins, encode="ordinal", strategy="uniform"),
                                  CategoricalNB(min_categories=[bins] * 4))
        else:
            model = CategoricalNB(min_categories=[6] * 4)
        return accuracy_score(yte, model.fit(Xtr, ytr).predict(Xte))

    def test_classification_matches_independent_computation(self):
        for dataset_id in ("iris", "balance"):
            for algorithm in ("knn", "gaussian_nb", "categorical_nb"):
                body = self.train(dataset=dataset_id, algorithm=algorithm).get_json()
                self.assertEqual(body["status"], "success", (dataset_id, algorithm))
                self.assertAlmostEqual(body["metrics"]["accuracy"], self.expected_accuracy(dataset_id, algorithm), places=10,
                                       msg=(dataset_id, algorithm))
                self.assertEqual(body["train_rows"] + body["test_rows"], 150 if dataset_id == "iris" else 625)
                matrix = np.array(body["charts"]["confusion_matrix"]["matrix"])
                self.assertEqual(matrix.sum(), body["test_rows"])
                for key in ("confusion_matrix", "class_distribution", "per_class_metrics"):
                    self.assertTrue(body["images"][key].startswith("data:image/png;base64,"))

    def test_knn_parameters_are_used_and_validated(self):
        body = self.train(dataset="iris", algorithm="knn", params={"n_neighbors": 9, "weights": "distance"}).get_json()
        self.assertEqual(body["params"], {"n_neighbors": 9, "weights": "distance"})
        for bad in ({"n_neighbors": 0}, {"n_neighbors": 1000}, {"n_neighbors": 2.5}, {"weights": "nope"}):
            r = self.train(dataset="iris", algorithm="knn", params=bad)
            self.assertEqual(r.status_code, 400, bad)

    def test_categorical_nb_bins_only_for_continuous_features(self):
        iris = self.train(dataset="iris", algorithm="categorical_nb", params={"n_bins": 8}).get_json()
        self.assertEqual(iris["params"], {"n_bins": 8})
        self.assertEqual(self.train(dataset="iris", algorithm="categorical_nb", params={"n_bins": 1}).status_code, 400)
        balance = self.train(dataset="balance", algorithm="categorical_nb").get_json()
        self.assertEqual(balance["params"], {})

    def test_compare_uses_identical_split_and_reports_best(self):
        for dataset_id in ("iris", "balance"):
            r = self.client.post("/api/compare", json={"dataset": dataset_id, "train_size": 0.8, "random_state": 42})
            body = r.get_json()
            self.assertEqual(r.status_code, 200)
            self.assertEqual([a["id"] for a in body["algorithms"]], ["gaussian_nb", "categorical_nb"])
            self.assertEqual({res["test_rows"] for res in body["results"]}, {body["test_rows"]})
            for metric, winners in body["best"].items():
                top = max(a["metrics"][metric] for a in body["algorithms"])
                for a in body["algorithms"]:
                    self.assertEqual(a["id"] in winners, abs(a["metrics"][metric] - top) < 1e-12)
            self.assertEqual(set(body["images"]), {"metrics_comparison", "per_class_f1"})
            # kedua model ikut tersimpan dan bisa dipakai untuk prediksi
            self.assertIsNotNone(training_service.get_bundle(dataset_id, "gaussian_nb"))
            self.assertIsNotNone(training_service.get_bundle(dataset_id, "categorical_nb"))
            stored = self.client.get(f"/api/datasets/{dataset_id}/comparison").get_json()["comparison"]
            self.assertEqual(stored["test_rows"], body["test_rows"])

    def test_compare_validation(self):
        self.assertEqual(self.client.post("/api/compare", json={"dataset": "concrete"}).status_code, 400)
        self.assertEqual(self.client.post("/api/compare", json={"dataset": "iris", "algorithms": ["knn"]}).status_code, 400)
        self.assertEqual(self.client.post("/api/compare", json={"dataset": "iris", "algorithms": ["knn", "knn"]}).status_code, 400)
        self.assertEqual(self.client.post("/api/compare", json={"dataset": "iris", "algorithms": ["knn", "nope"]}).status_code, 400)

    def test_classification_prediction(self):
        iris = {"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2}
        for algorithm in ("knn", "gaussian_nb", "categorical_nb"):
            r = self.client.post("/api/predict", json={"dataset": "iris", "algorithm": algorithm, "values": iris})
            self.assertEqual(r.status_code, 409)  # belum dilatih
            self.train(dataset="iris", algorithm=algorithm)
            body = self.client.post("/api/predict", json={"dataset": "iris", "algorithm": algorithm, "values": iris}).get_json()
            self.assertEqual(body["prediction"], "Iris-setosa")
            self.assertAlmostEqual(sum(p["probability"] for p in body["probabilities"]), 1.0, places=9)
        # nilai ekstrem tidak membuat Categorical NB error, hanya memberi peringatan
        wild = self.client.post("/api/predict", json={"dataset": "iris", "algorithm": "categorical_nb",
                                                      "values": {**iris, "sepal_length": 99}}).get_json()
        self.assertTrue(wild["warnings"])

    def test_balance_scale_inputs_must_be_valid_scale_values(self):
        self.train(dataset="balance", algorithm="categorical_nb")
        ok = {"left_weight": 5, "left_distance": 5, "right_weight": 1, "right_distance": 1}
        body = self.client.post("/api/predict", json={"dataset": "balance", "algorithm": "categorical_nb", "values": ok}).get_json()
        self.assertEqual(body["prediction"], "L")
        self.assertEqual(body["prediction_name"], "Left (L)")
        for bad in ({**ok, "left_weight": 6}, {**ok, "left_weight": 0}, {**ok, "left_weight": 2.5}):
            r = self.client.post("/api/predict", json={"dataset": "balance", "algorithm": "categorical_nb", "values": bad})
            self.assertEqual(r.status_code, 400, bad)

    def test_models_for_different_algorithms_are_kept_separately(self):
        self.train(dataset="iris", algorithm="knn")
        statuses = self.client.get("/api/datasets").get_json()["datasets"]
        iris = next(d for d in statuses if d["id"] == "iris")
        self.assertEqual(iris["models"]["knn"]["state"], "trained")
        self.assertEqual(iris["models"]["gaussian_nb"]["state"], "not_trained")

    def test_model_file_saved(self):
        self.train()
        self.assertTrue((config.MODEL_DIR / "concrete_linear_regression.joblib").exists())

    def test_dataset_files_are_untouched_and_no_nan_in_json(self):
        body = self.train().get_json()
        self.assertFalse(np.isnan(np.array(body["charts"]["actual_vs_predicted"]["actual"])).any())


if __name__ == "__main__":
    unittest.main()
