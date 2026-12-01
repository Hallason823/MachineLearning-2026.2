from datetime import date

import numpy as np
import pandas as pd

from dashboard.config import (
    BIKE_FEATURE_COLUMNS,
    CHURN_FEATURE_COLUMNS,
    CONTRACT_OPTIONS,
    INTERNET_ADDON_OPTIONS,
    INTERNET_OPTIONS,
    MULTIPLE_LINES_OPTIONS,
    PAYMENT_OPTIONS,
    YES_NO_OPTIONS,
)


def _require_range(name, value, minimum, maximum):
    if not minimum <= value <= maximum:
        raise ValueError(f"{name} deve estar entre {minimum} e {maximum}.")


def _require_category(name, value, choices):
    if value not in choices:
        raise ValueError(f"Categoria inválida para {name}: {value}.")


def build_bike_features(
    prediction_date: date,
    hour: int,
    season: int,
    holiday: bool,
    weather_situation: int,
    temperature_celsius: float,
    humidity_percent: float,
    wind_speed_kmh: float,
):
    if prediction_date.year not in (2011, 2012):
        raise ValueError("A simulação aceita somente datas de 2011 e 2012.")
    _require_range("Hora", hour, 0, 23)
    _require_range("Estação", season, 1, 4)
    _require_range("Situação climática", weather_situation, 1, 4)
    _require_range("Temperatura", temperature_celsius, -8.0, 39.0)
    _require_range("Umidade", humidity_percent, 0.0, 100.0)
    _require_range("Velocidade do vento", wind_speed_kmh, 0.0, 67.0)

    weekday = prediction_date.isoweekday() % 7
    month = prediction_date.month
    holiday_value = int(holiday)
    working_day = int(weekday not in (0, 6) and not holiday)

    row = {
        "season": season,
        "year": prediction_date.year - 2011,
        "holiday": holiday_value,
        "weekday": weekday,
        "working_day": working_day,
        "weather_situation": weather_situation,
        "temperature": (temperature_celsius + 8.0) / 47.0,
        "humidity": humidity_percent / 100.0,
        "wind_speed": wind_speed_kmh / 67.0,
        "hour_sin": np.sin(2 * np.pi * hour / 24),
        "hour_cos": np.cos(2 * np.pi * hour / 24),
        "month_sin": np.sin(2 * np.pi * month / 12),
        "month_cos": np.cos(2 * np.pi * month / 12),
    }
    return pd.DataFrame([row], columns=BIKE_FEATURE_COLUMNS)


def build_churn_features(values):
    row = dict(values)

    if row["phoneservice"] == "No":
        row["multiplelines"] = "No phone service"
    if row["internetservice"] == "No":
        for column in (
            "onlinesecurity",
            "onlinebackup",
            "deviceprotection",
            "techsupport",
            "streamingtv",
            "streamingmovies",
        ):
            row[column] = "No internet service"

    for column in ("gender",):
        _require_category(column, row[column], ["Female", "Male"])
    for column in ("partner", "dependents", "phoneservice", "paperlessbilling"):
        _require_category(column, row[column], YES_NO_OPTIONS)
    _require_category("multiplelines", row["multiplelines"], MULTIPLE_LINES_OPTIONS)
    _require_category("internetservice", row["internetservice"], INTERNET_OPTIONS)
    for column in (
        "onlinesecurity",
        "onlinebackup",
        "deviceprotection",
        "techsupport",
        "streamingtv",
        "streamingmovies",
    ):
        _require_category(column, row[column], INTERNET_ADDON_OPTIONS)
    _require_category("contract", row["contract"], CONTRACT_OPTIONS)
    _require_category("paymentmethod", row["paymentmethod"], PAYMENT_OPTIONS)
    _require_range("seniorcitizen", int(row["seniorcitizen"]), 0, 1)
    _require_range("tenure", int(row["tenure"]), 0, 72)
    _require_range("monthlycharges", float(row["monthlycharges"]), 0.0, 200.0)

    total_charges = row.get("totalcharges")
    if total_charges is not None and not pd.isna(total_charges):
        _require_range("totalcharges", float(total_charges), 0.0, 10000.0)
    else:
        row["totalcharges"] = np.nan

    missing = set(CHURN_FEATURE_COLUMNS) - set(row)
    if missing:
        raise ValueError(f"Campos ausentes: {', '.join(sorted(missing))}.")
    return pd.DataFrame([row], columns=CHURN_FEATURE_COLUMNS)
