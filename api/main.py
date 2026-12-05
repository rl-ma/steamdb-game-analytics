"""Model-serving API: predicts whether a Steam game keeps its players.

- Serves models:/steam-staying-power@champion from MLflow. A background thread loads it and
  checks every MODEL_REFRESH_SEC for a newer champion (after retraining), so requests never wait
  on MLflow. Until a model is loaded, /predict returns a placeholder with model_ready=false.
- Logs every prediction to the Postgres table `predictions` (DATABASE_URL). If the database is
  missing or down, the prediction is still returned.
- Exposes request count, latency and errors for Prometheus at /metrics.
"""

from __future__ import annotations

import logging
import os
import threading
import uuid
from contextlib import asynccontextmanager
from datetime import date

import numpy as np
import pandas as pd
from fastapi import FastAPI, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from pydantic import BaseModel, Field

log = logging.getLogger("api")

MODEL_NAME = os.getenv("REGISTERED_MODEL_NAME", "steam-staying-power")
MODEL_ALIAS = os.getenv("MODEL_ALIAS", "champion")
MODEL_REFRESH_SEC = float(os.getenv("MODEL_REFRESH_SEC", "30"))
PLACEHOLDER_PROBABILITY = 0.5
DEFAULT_THRESHOLD = 0.29  # used only until the model version's decision_threshold tag is read

INPUT_COLUMNS = [
    "name",
    "release_date",
    "regular_price",
    "required_age",
    "achievements",
    "n_languages",
    "n_audio_languages",
    "n_screenshots",
    "mac",
    "linux",
    "has_content_notes",
    "genres",
    "categories",
]

REQUEST_COUNT = Counter(
    "api_requests_total",
    "Total number of API requests",
    ["method", "endpoint", "status"],
)
REQUEST_LATENCY = Histogram(
    "api_request_duration_seconds",
    "API request duration in seconds",
    ["endpoint"],
)
ERROR_COUNT = Counter(
    "api_errors_total",
    "Total number of API errors",
    ["endpoint"],
)


# ---------------------------------------------------------------- model state
class ModelState:
    """The currently served model. Swapped as a whole, so requests always see a consistent set."""

    def __init__(self) -> None:
        self.model = None
        self.version: str | None = None
        self.threshold = DEFAULT_THRESHOLD

    @property
    def ready(self) -> bool:
        return self.model is not None


state = ModelState()
_stop = threading.Event()


def load_champion(current_version: str | None = None):
    """Return (model, version, threshold) for the current champion, or None if unchanged."""
    import mlflow
    from mlflow.tracking import MlflowClient

    client = MlflowClient()
    version = client.get_model_version_by_alias(MODEL_NAME, MODEL_ALIAS)
    if current_version is not None and str(version.version) == current_version:
        return None
    model = mlflow.pyfunc.load_model(f"models:/{MODEL_NAME}@{MODEL_ALIAS}")
    threshold = float(version.tags.get("decision_threshold", DEFAULT_THRESHOLD))
    return model, str(version.version), threshold


def refresh_model() -> bool:
    """Load the champion if it is new. Returns True if a model was (re)loaded."""
    try:
        loaded = load_champion(state.version)
    except Exception as exc:  # noqa: BLE001 - no model yet, or MLflow not reachable
        log.info("Champion model not available yet: %s", exc)
        return False
    if loaded is None:
        return False
    state.model, state.version, state.threshold = loaded
    log.info("Serving %s v%s (threshold %.4f)", MODEL_NAME, state.version, state.threshold)
    return True


def _model_refresher() -> None:
    while not _stop.is_set():
        refresh_model()
        _stop.wait(MODEL_REFRESH_SEC)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if os.getenv("MLFLOW_TRACKING_URI"):
        threading.Thread(target=_model_refresher, daemon=True).start()
    else:
        log.warning("MLFLOW_TRACKING_URI not set: serving placeholder predictions")
    yield
    _stop.set()


app = FastAPI(title="Steam Staying Power API", version="1.0.0", lifespan=lifespan)


# ---------------------------------------------------------------- schemas
class GameInput(BaseModel):
    name: str = Field(min_length=1)
    release_date: date
    regular_price: float = Field(ge=0)
    required_age: float = Field(ge=0)
    achievements: float = Field(ge=0)
    n_languages: float = Field(ge=0)
    n_audio_languages: float = Field(ge=0)
    n_screenshots: float = Field(ge=0)
    mac: bool
    linux: bool
    has_content_notes: bool
    genres: str
    categories: str


class PredictionResponse(BaseModel):
    prediction_id: str
    probability: float
    prediction: bool
    model_ready: bool
    model_version: str | None = None


def to_frame(game: GameInput) -> pd.DataFrame:
    """One-row DataFrame in the model's input schema (release_date as a YYYY-MM-DD string)."""
    row = game.model_dump()
    row["release_date"] = game.release_date.isoformat()
    return pd.DataFrame([row], columns=INPUT_COLUMNS)


def positive_probability(raw) -> float:
    """The pyfunc returns predict_proba output; column 1 is P(game keeps its players)."""
    proba = np.asarray(raw, dtype=float)
    return float(proba[0, 1] if proba.ndim == 2 else proba[0])


# ---------------------------------------------------------------- prediction logging
_db_lock = threading.Lock()
_db_conn = None

INSERT_SQL = (
    "INSERT INTO predictions (prediction_id, " + ", ".join(INPUT_COLUMNS) + ", probability, "
    "label, model_version) VALUES (" + ", ".join(["%s"] * (len(INPUT_COLUMNS) + 4)) + ")"
)


def log_prediction(
    prediction_id: str,
    frame: pd.DataFrame,
    probability: float,
    label: int,
    model_version: str | None,
) -> bool:
    """Insert one row into `predictions`. Never raises: logging must not break serving."""
    global _db_conn
    url = os.getenv("DATABASE_URL")
    if not url:
        return False
    values = [prediction_id, *frame.iloc[0].tolist(), probability, label, model_version]
    values = [v.item() if isinstance(v, np.generic) else v for v in values]
    with _db_lock:
        for attempt in range(2):  # reconnect once if the connection dropped
            try:
                if _db_conn is None or _db_conn.closed:
                    import psycopg

                    _db_conn = psycopg.connect(url, autocommit=True, connect_timeout=3)
                _db_conn.execute(INSERT_SQL, values)
                return True
            except Exception as exc:  # noqa: BLE001
                _db_conn = None
                if attempt == 1:
                    log.warning("Could not log prediction %s: %s", prediction_id, exc)
    return False


# ---------------------------------------------------------------- routes
@app.middleware("http")
async def track_requests(request: Request, call_next):
    endpoint = request.url.path

    with REQUEST_LATENCY.labels(endpoint=endpoint).time():
        try:
            response = await call_next(request)
        except Exception:
            REQUEST_COUNT.labels(method=request.method, endpoint=endpoint, status="500").inc()
            ERROR_COUNT.labels(endpoint=endpoint).inc()
            raise

    REQUEST_COUNT.labels(
        method=request.method, endpoint=endpoint, status=str(response.status_code)
    ).inc()
    if response.status_code >= 400:
        ERROR_COUNT.labels(endpoint=endpoint).inc()
    return response


@app.post("/predict", response_model=PredictionResponse)
def predict(game: GameInput):
    """Predict for one game and log it. Placeholder until the champion model is loaded."""
    model, version, threshold = state.model, state.version, state.threshold
    frame = to_frame(game)
    if model is not None:
        probability = positive_probability(model.predict(frame))
    else:
        probability = PLACEHOLDER_PROBABILITY
    prediction = probability >= threshold
    prediction_id = str(uuid.uuid4())
    log_prediction(prediction_id, frame, probability, int(prediction), version)
    return PredictionResponse(
        prediction_id=prediction_id,
        probability=probability,
        prediction=prediction,
        model_ready=model is not None,
        model_version=version,
    )


@app.get("/health")
def health():
    return {"status": "ok", "model_ready": state.ready, "model_version": state.version}


@app.get("/metrics")
def metrics():
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


if __name__ == "__main__":  # pragma: no cover
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", "8000")))
