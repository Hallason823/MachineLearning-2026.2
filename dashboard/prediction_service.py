from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class BikePrediction:
    rentals: int
    raw_prediction: float


@dataclass(frozen=True)
class ChurnPrediction:
    probability: float
    threshold: float
    prioritize_retention: bool


def predict_bike(model, features):
    prediction = float(np.asarray(model.predict(features)).ravel()[0])
    if not np.isfinite(prediction):
        raise ValueError("O modelo retornou uma previsão inválida.")
    prediction = max(0.0, prediction)
    return BikePrediction(rentals=round(prediction), raw_prediction=prediction)


def predict_churn(model, features, threshold):
    probability = float(np.asarray(model.predict_proba(features))[:, 1][0])
    if not 0.0 <= probability <= 1.0:
        raise ValueError("O modelo retornou uma probabilidade inválida.")
    return ChurnPrediction(
        probability=probability,
        threshold=float(threshold),
        prioritize_retention=probability >= threshold,
    )
