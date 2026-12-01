from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
BIKE_MODEL_PATH = ARTIFACTS_DIR / "bike_random_forest.joblib"
CHURN_MODEL_PATH = ARTIFACTS_DIR / "churn_random_forest.joblib"
METADATA_PATH = ARTIFACTS_DIR / "model_metadata.json"

BIKE_FEATURE_COLUMNS = [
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

CHURN_FEATURE_COLUMNS = [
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

YES_NO_OPTIONS = ["No", "Yes"]
MULTIPLE_LINES_OPTIONS = ["No", "No phone service", "Yes"]
INTERNET_OPTIONS = ["DSL", "Fiber optic", "No"]
INTERNET_ADDON_OPTIONS = ["No", "No internet service", "Yes"]
CONTRACT_OPTIONS = ["Month-to-month", "One year", "Two year"]
PAYMENT_OPTIONS = [
    "Bank transfer (automatic)",
    "Credit card (automatic)",
    "Electronic check",
    "Mailed check",
]

SEASON_OPTIONS = {
    "Inverno (código 1)": 1,
    "Primavera (código 2)": 2,
    "Verão (código 3)": 3,
    "Outono (código 4)": 4,
}
WEATHER_OPTIONS = {
    "Céu limpo ou poucas nuvens": 1,
    "Névoa ou nublado": 2,
    "Chuva ou neve leve": 3,
    "Chuva forte, neve ou nevoeiro": 4,
}
