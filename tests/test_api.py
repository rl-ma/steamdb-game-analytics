"""Unit tests for the model API (no MLflow or Postgres needed)."""

import numpy as np
import pytest
from fastapi.testclient import TestClient

from api import main

VALID = {
    "name": "Unit Test Tactics",
    "release_date": "2022-05-12",
    "regular_price": 24.99,
    "required_age": 0,
    "achievements": 40,
    "n_languages": 8,
    "n_audio_languages": 1,
    "n_screenshots": 12,
    "mac": True,
    "linux": False,
    "has_content_notes": False,
    "genres": "Strategy,Indie",
    "categories": "Single-player",
}


class FakeModel:
    def __init__(self, p: float):
        self.p = p
        self.frames = []

    def predict(self, frame):
        self.frames.append(frame)
        return np.array([[1 - self.p, self.p]])


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(main, "state", main.ModelState())
    monkeypatch.delenv("DATABASE_URL", raising=False)
    return TestClient(main.app)  # no `with`: the MLflow refresher thread is not started


def test_placeholder_until_model_is_loaded(client):
    body = client.post("/predict", json=VALID).json()
    assert body["model_ready"] is False
    assert 0.0 <= body["probability"] <= 1.0
    assert isinstance(body["prediction"], bool)
    assert body["prediction_id"]
    assert client.get("/health").json() == {
        "status": "ok",
        "model_ready": False,
        "model_version": None,
    }


def test_uses_loaded_model_and_its_threshold(client, monkeypatch):
    fake = FakeModel(p=0.35)
    main.state.model, main.state.version, main.state.threshold = fake, "4", 0.30
    logged = []
    monkeypatch.setattr(main, "log_prediction", lambda *args: logged.append(args) or True)

    body = client.post("/predict", json=VALID).json()

    assert body["probability"] == pytest.approx(0.35)
    assert body["prediction"] is True  # 0.35 >= 0.30 threshold from the model version tag
    assert body["model_ready"] is True and body["model_version"] == "4"
    frame = fake.frames[0]
    assert list(frame.columns) == main.INPUT_COLUMNS
    assert frame.loc[0, "release_date"] == "2022-05-12"
    assert logged[0][0] == body["prediction_id"] and logged[0][3] == 1


@pytest.mark.parametrize(
    "bad",
    [{**VALID, "regular_price": -5}, {k: v for k, v in VALID.items() if k != "genres"}],
)
def test_invalid_input_returns_422(client, bad):
    assert client.post("/predict", json=bad).status_code == 422


def test_refresh_keeps_placeholder_when_mlflow_unavailable(monkeypatch):
    monkeypatch.setattr(main, "state", main.ModelState())

    def boom(current_version=None):
        raise RuntimeError("MLflow not reachable")

    monkeypatch.setattr(main, "load_champion", boom)
    assert main.refresh_model() is False
    assert main.state.ready is False


def test_log_prediction_skips_without_database(monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    frame = main.to_frame(main.GameInput(**VALID))
    assert main.log_prediction("id-1", frame, 0.4, 1, None) is False
