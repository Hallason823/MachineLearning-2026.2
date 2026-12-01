# Model artifacts

This folder receives the fitted pipelines used by the Streamlit application:

- `bike_random_forest.joblib`;
- `churn_random_forest.joblib`;
- `model_metadata.json`.

Generate them from the repository root with `python scripts/export_models.py`.
The serialized files must be generated and served with compatible Python,
scikit-learn, NumPy, pandas and joblib versions.
