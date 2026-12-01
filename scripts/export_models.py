"""Train the selected final pipelines and export the Streamlit artifacts."""

import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    root_mean_squared_error,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ROOT_DIR = Path(__file__).resolve().parents[1]
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
BIKE_DATA_PATH = ROOT_DIR / "datas" / "processed" / "bike_sharing" / "hour.csv"
CHURN_DATA_PATH = ROOT_DIR / "datas" / "processed" / "telco_churn" / "telco_churn_etl.csv"
SEED = 42
TEST_SIZE = 0.20

BIKE_FEATURES = [
    "season",
    "year",
    "holiday",
    "weekday",
    "working_day",
    "weather_situation",
    "temperature",
    "humidity",
    "wind_speed",
    "hour_sin",
    "hour_cos",
    "month_sin",
    "month_cos",
]
BIKE_CATEGORICAL = [
    "season",
    "year",
    "holiday",
    "weekday",
    "working_day",
    "weather_situation",
]
BIKE_NUMERIC = [
    "temperature",
    "humidity",
    "wind_speed",
    "hour_sin",
    "hour_cos",
    "month_sin",
    "month_cos",
]

CHURN_NUMERIC = ["tenure", "monthlycharges", "totalcharges"]
CHURN_BINARY = ["seniorcitizen"]
CHURN_CATEGORICAL = [
    "gender",
    "partner",
    "dependents",
    "phoneservice",
    "multiplelines",
    "internetservice",
    "onlinesecurity",
    "onlinebackup",
    "deviceprotection",
    "techsupport",
    "streamingtv",
    "streamingmovies",
    "contract",
    "paperlessbilling",
    "paymentmethod",
]
CHURN_FEATURES = [
    "gender",
    "seniorcitizen",
    "partner",
    "dependents",
    "tenure",
    "phoneservice",
    "multiplelines",
    "internetservice",
    "onlinesecurity",
    "onlinebackup",
    "deviceprotection",
    "techsupport",
    "streamingtv",
    "streamingmovies",
    "contract",
    "paperlessbilling",
    "paymentmethod",
    "monthlycharges",
    "totalcharges",
]


def train_bike_model():
    data = pd.read_csv(BIKE_DATA_PATH, parse_dates=["date"])
    data["timestamp"] = data["date"] + pd.to_timedelta(data["hour"], unit="h")
    data = data.sort_values("timestamp").reset_index(drop=True)
    split_index = int(len(data) * (1 - TEST_SIZE))

    train = data.iloc[:split_index]
    test = data.iloc[split_index:]
    x_train = train[BIKE_FEATURES]
    y_train = train["total_rentals"]
    x_test = test[BIKE_FEATURES]
    y_test = test["total_rentals"]

    preprocessor = ColumnTransformer([
        ("num", StandardScaler(), BIKE_NUMERIC),
        (
            "cat",
            OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False),
            BIKE_CATEGORICAL,
        ),
    ])
    model = Pipeline([
        ("prep", preprocessor),
        (
            "model",
            RandomForestRegressor(
                n_estimators=200,
                max_depth=None,
                min_samples_leaf=1,
                max_features=0.8,
                random_state=SEED,
                n_jobs=-1,
            ),
        ),
    ])
    model.fit(x_train, y_train)
    prediction = model.predict(x_test)
    rmse = root_mean_squared_error(y_test, prediction)
    if not np.isfinite(prediction).all():
        raise ValueError("The bike model produced non-finite predictions.")
    return model, {
        "model": "RandomForestRegressor",
        "features": BIKE_FEATURES,
        "test_rmse": float(rmse),
        "test_period_start": str(test["timestamp"].min()),
        "test_period_end": str(test["timestamp"].max()),
        "limitation": (
            "Simulador histórico treinado com dados agregados de Washington, D.C., "
            "em 2011–2012. Não prevê demanda por estação nem incorpora erro de previsão do tempo."
        ),
    }


def build_churn_preprocessor():
    return ColumnTransformer([
        (
            "num",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]),
            CHURN_NUMERIC,
        ),
        ("bin", "passthrough", CHURN_BINARY),
        (
            "cat",
            OneHotEncoder(drop="if_binary", handle_unknown="ignore", sparse_output=False),
            CHURN_CATEGORICAL,
        ),
    ])


def train_churn_model():
    data = pd.read_csv(CHURN_DATA_PATH)
    x = data[CHURN_FEATURES]
    y = data["churn"].astype(int)
    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=SEED,
    )

    model = Pipeline([
        ("prep", build_churn_preprocessor()),
        (
            "clf",
            RandomForestClassifier(
                n_estimators=300,
                max_features="sqrt",
                max_depth=8,
                min_samples_leaf=10,
                random_state=SEED,
                n_jobs=-1,
            ),
        ),
    ])
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    out_of_fold_probability = cross_val_predict(
        model,
        x_train,
        y_train,
        cv=cv,
        method="predict_proba",
        n_jobs=-1,
    )[:, 1]
    precisions, recalls, thresholds = precision_recall_curve(y_train, out_of_fold_probability)
    threshold_table = pd.DataFrame({
        "threshold": thresholds,
        "precision": precisions[:-1],
        "recall": recalls[:-1],
    })
    eligible = threshold_table[threshold_table["recall"] >= 0.80]
    selected = eligible.sort_values(
        ["precision", "recall", "threshold"],
        ascending=[False, False, False],
    ).iloc[0]
    threshold = float(selected["threshold"])

    model.fit(x_train, y_train)
    probability = model.predict_proba(x_test)[:, 1]
    prediction = (probability >= threshold).astype(int)
    if not np.isfinite(probability).all():
        raise ValueError("The churn model produced non-finite probabilities.")
    return model, {
        "model": "RandomForestClassifier",
        "features": CHURN_FEATURES,
        "threshold": threshold,
        "test_recall": float(recall_score(y_test, prediction)),
        "test_precision": float(precision_score(y_test, prediction, zero_division=0)),
        "test_pr_auc": float(average_precision_score(y_test, probability)),
        "limitation": (
            "Modelo acadêmico treinado em uma base histórica da IBM. A probabilidade deve "
            "somente priorizar uma fila de retenção e não autoriza decisões automáticas."
        ),
    }


def main():
    np.random.seed(SEED)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    bike_model, bike_metadata = train_bike_model()
    churn_model, churn_metadata = train_churn_model()

    joblib.dump(bike_model, ARTIFACTS_DIR / "bike_random_forest.joblib", compress=3)
    joblib.dump(churn_model, ARTIFACTS_DIR / "churn_random_forest.joblib", compress=3)

    metadata = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "random_seed": SEED,
        "runtime": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "joblib": joblib.__version__,
        },
        "bike": bike_metadata,
        "churn": churn_metadata,
    }
    with (ARTIFACTS_DIR / "model_metadata.json").open("w", encoding="utf-8") as output:
        json.dump(metadata, output, ensure_ascii=False, indent=2)

    print("Artifacts exported to:", ARTIFACTS_DIR)
    print("Bike test RMSE:", round(bike_metadata["test_rmse"], 3))
    print("Churn threshold:", round(churn_metadata["threshold"], 4))
    print("Churn test recall:", round(churn_metadata["test_recall"], 4))
    print("Churn test precision:", round(churn_metadata["test_precision"], 4))


if __name__ == "__main__":
    main()
