"""Prefect flow that trains, tracks and registers the model. The same flow is used for retraining.

Run `python -m steam_mlops.flow` to serve it as the deployment `steam-training/retrain`. On start
it trains once if the MLflow registry has no @champion yet, so `docker compose up` ends with a model
the API can load. Monitoring starts a retraining run through Prefect's REST API (see `retrain.py`).
"""

from __future__ import annotations

import logging
import os
import threading
import time

from mlflow.tracking import MlflowClient
from prefect import flow, task
from prefect.cache_policies import NO_CACHE

from steam_mlops import config, retrain, train

FLOW_NAME = "steam-training"
DEPLOYMENT_NAME = "retrain"

log = logging.getLogger(__name__)


# NO_CACHE: the inputs are large DataFrames, and every run should really retrain.
@task(name="prepare-data", retries=2, retry_delay_seconds=30, cache_policy=NO_CACHE)
def prepare_data_task() -> dict:
    """Download (once), filter, split and label the data."""
    return train.prepare_data(config.RAW_DIR)


@task(name="train-candidates", cache_policy=NO_CACHE)
def train_candidates_task(prepared: dict):
    """Fit and log the 7 candidate models to MLflow."""
    return train.train_candidates(prepared)


@task(name="register-best", cache_policy=NO_CACHE)
def register_best_task(results) -> dict:
    """Register the best candidate and move the @champion alias to it."""
    return train.register_best(results)


@flow(name=FLOW_NAME, log_prints=True)
def training_flow(reason: str = "manual") -> dict:
    """Train all candidates and promote the best one. `reason` shows why the run started."""
    print(f"Training run started (reason: {reason})")
    prepared = prepare_data_task()
    results = train_candidates_task(prepared)
    registered = register_best_task(results)
    print(
        f"New champion: {registered['name']} v{registered['version']} ({registered['candidate']})"
    )
    return registered


def champion_version(client) -> str | None:
    """Version currently aliased @champion, or None if there is none (or MLflow is unreachable)."""
    try:
        version = client.get_model_version_by_alias(
            config.REGISTERED_MODEL_NAME, config.CHAMPION_ALIAS
        )
    except Exception:  # noqa: BLE001 - no model, no alias, or server not up yet
        return None
    return str(version.version)


def wait_for_mlflow(client, timeout_sec: float = 120.0, interval_sec: float = 5.0) -> bool:
    """Wait until the MLflow server answers, so the first run does not fail at startup."""
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        try:
            client.search_experiments(max_results=1)
            return True
        except Exception:  # noqa: BLE001 - server still starting
            time.sleep(interval_sec)
    return False


def _start_initial_training(timeout_sec: float = 300.0) -> None:
    """Once the deployment is being served, start the first training run through it."""
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        try:
            run_id = retrain.trigger_retraining(reason="initial")
        except Exception:  # noqa: BLE001 - deployment not registered yet
            time.sleep(3)
            continue
        log.info("Started initial training run %s", run_id)
        return
    log.warning("Could not start the initial training run")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    client = MlflowClient(tracking_uri=config.MLFLOW_TRACKING_URI)
    if not wait_for_mlflow(client):
        log.warning("MLflow at %s did not answer; serving anyway", config.MLFLOW_TRACKING_URI)
    train_on_start = os.getenv("TRAIN_ON_START", "true").lower() in {"1", "true", "yes", "on"}
    if train_on_start and champion_version(client) is None:
        # Started through the deployment (not in this process) so the served runner picks it up
        # and it shows in the Prefect UI like any retraining run.
        log.info("No @champion in the registry yet: the initial training starts once serving")
        threading.Thread(target=_start_initial_training, daemon=True).start()
    training_flow.serve(
        name=DEPLOYMENT_NAME,
        description="Retrain all candidates and move @champion (triggered by drift monitoring).",
        tags=["training", "retraining"],
    )


if __name__ == "__main__":
    main()
