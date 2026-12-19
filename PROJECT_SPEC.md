# ML Playground — Project Specification for AI Agent

## 1. Project goal
Build a local web application for exploring four tabular machine-learning datasets. The interface is a single-page dashboard with dataset-based navigation. Users should select a dataset first; controls and content must adapt to the selected dataset.

The initial concrete-strength workflow must use **Linear Regression only**. Do not add Random Forest, Decision Tree, Ridge, Lasso, or algorithm-comparison menus unless the user later requests them.

## 2. Dataset slots
The expected four datasets are:
1. Concrete Compressive Strength — regression.
2. House Price — regression.
3. Balance Scale — classification.
4. Iris — classification.

The actual four data files will be supplied separately. Inspect those files directly before implementing data loading. Do not assume filenames, separators, encodings, target-column names, missing-value patterns, or feature columns. Do not fabricate dataset statistics.

### Concrete dataset known schema
The sample shown in the conversation contains these columns:
- Cement
- Blast Furnace Slag
- Fly Ash
- Water
- Superplasticizer
- Coarse Aggregate
- Fine Aggregate
- Age
- Concrete compressive strength (MPa)

The first eight columns are candidate input features (X); compressive strength is the target (y). Verify exact column names and data types against the full supplied file.

## 3. UI requirements
- Dark, clean, responsive dashboard.
- Sidebar dataset navigation and matching top tabs.
- Dataset overview cards: row count, feature count, selected model, model status.
- Dataset-specific target and feature preview.
- Train/test split control, default 80:20; user-adjustable from 60:40 to 90:10.
- Random state field, default 42.
- Training button.
- Evaluation section with MAE, MSE, RMSE, and R² for regression.
- Regression visualizations: actual-vs-predicted, residual plot, and target/feature correlation.
- Prediction section with dynamically generated input controls based on selected dataset features.
- Show prediction value and relevant unit where applicable.
- Handle loading, empty, error, and successful states clearly.

## 4. Modeling requirements
### Concrete (initial implementation)
- Use `sklearn.linear_model.LinearRegression`.
- Split data using `train_test_split`; default train size 0.80 and random_state 42.
- Fit preprocessing only on training data if preprocessing is needed. Avoid data leakage.
- Handle missing values and non-numeric columns deliberately; document decisions.
- Evaluate on the held-out test set with MAE, MSE, RMSE, and R².
- Save the fitted pipeline/model using joblib under `models/`.
- Prediction inputs must follow the exact feature order used during training.
- Do not claim good performance without actually training and evaluating on the provided full dataset.

### House Price
- Regression dataset. Inspect its target and features before wiring its form.
- Keep the UI dataset-specific. Do not assume it shares concrete feature columns.
- Algorithm scope is to be confirmed by the user; the concrete workflow is Linear Regression first.

### Balance Scale and Iris
- These are classification tasks, not regression tasks.
- Do not apply Linear Regression or regression metrics to them.
- Inspect labels and features; prepare task-appropriate classification workflow separately.
- If no classifier has been requested yet, show a clear “classification model pending” state rather than silently selecting one.

## 5. Suggested architecture
```text
ml_playground/
├── app.py
├── PROJECT_SPEC.md
├── README.md
├── requirements.txt
├── datasets/
│   ├── (four user-provided dataset files)
├── models/
│   └── (trained model artifacts)
├── services/
│   ├── data_service.py
│   ├── training_service.py
│   └── prediction_service.py
├── templates/
│   └── index.html
└── static/
    ├── css/
    │   └── style.css
    └── js/
        └── app.js
```

## 6. Backend/API contract
Implement and document these endpoints:
- `GET /api/datasets`: dataset metadata and detected schema/status.
- `GET /api/datasets/<dataset_id>/preview`: row count, columns, sample rows, missing-value summary, and descriptive statistics.
- `POST /api/train`: accepts `dataset`, `train_size`, and `random_state`; returns training status, metrics, chart series, and model metadata.
- `POST /api/predict`: accepts `dataset` and a feature-value object; validates inputs and returns prediction.

Return JSON errors with useful messages and appropriate HTTP status codes. Never expose Python stack traces to the browser.

## 7. Suggested response shape for training
```json
{
  "status": "success",
  "dataset": "concrete",
  "algorithm": "Linear Regression",
  "train_rows": 0,
  "test_rows": 0,
  "metrics": {
    "mae": 0.0,
    "mse": 0.0,
    "rmse": 0.0,
    "r2": 0.0
  },
  "charts": {
    "actual_vs_predicted": {"actual": [], "predicted": []},
    "residuals": {"predicted": [], "residual": []},
    "correlation": {"labels": [], "matrix": []}
  }
}
```
These are schema examples, not expected results. Populate with real computed values only.

## 8. AI-agent instructions
1. Read this entire file first.
2. Inspect all four dataset files in `datasets/`.
3. Report detected filenames, row/column counts, column names, target candidates, data types, missing values, and task type before coding assumptions.
4. Implement the concrete Linear Regression workflow end-to-end first.
5. Preserve the supplied UI style and dataset-first navigation.
6. Do not fabricate data, metrics, model results, or column names.
7. Keep classification datasets separate from regression workflows.
8. Add clear comments and update README with exact run instructions.
9. Test endpoints and prediction flow with the real supplied datasets.
10. List any unresolved assumptions or missing information at the end.

## 9. Out of scope for the first pass
- User authentication and accounts.
- Database persistence.
- Cloud deployment.
- Algorithm leaderboard/model comparison.
- Automated selection of an unrequested classifier.
- Synthetic replacement data presented as if it came from the user.
