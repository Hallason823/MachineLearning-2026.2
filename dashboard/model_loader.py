import json
from functools import lru_cache

import joblib

from dashboard.config import BIKE_MODEL_PATH, CHURN_MODEL_PATH, METADATA_PATH


class ArtifactUnavailableError(RuntimeError):
    """Raised when the generated model artifacts are not available."""


def _require_artifact(path):
    if not path.exists():
        raise ArtifactUnavailableError(
            f"Artefato ausente: {path.name}. Execute `python scripts/export_models.py`."
        )
    return path


@lru_cache(maxsize=1)
def load_bike_model():
    return joblib.load(_require_artifact(BIKE_MODEL_PATH))


@lru_cache(maxsize=1)
def load_churn_model():
    return joblib.load(_require_artifact(CHURN_MODEL_PATH))


@lru_cache(maxsize=1)
def load_metadata():
    path = _require_artifact(METADATA_PATH)
    with path.open(encoding="utf-8") as metadata_file:
        return json.load(metadata_file)
