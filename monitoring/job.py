"""Monitoring job: checks the latest predictions for drift every MONITOR_INTERVAL_SEC.

Each run reads the newest rows from `predictions` (plus true labels from `ground_truth`
when they exist), compares the 13 inputs with the reference sample using Evidently,
writes one row to `drift_metrics` for Grafana, and starts a Prefect retrain on drift.

Run with: python -m monitoring.job
"""

import json
import logging
import os
import time
import urllib.request
from pathlib import Path

import pandas as pd
import psycopg
from psycopg.types.json import Jsonb

from monitoring.decision import enough_rows, performance, should_retrain
from steam_mlops.drift import check_drift
from steam_mlops.features import INPUT_COLUMNS

log = logging.getLogger("monitoring")

DATABASE_URL = os.getenv("DATABASE_URL", "")
PREFECT_API_URL = os.getenv("PREFECT_API_URL", "").rstrip("/")
INTERVAL_SEC = float(os.getenv("MONITOR_INTERVAL_SEC", "60"))
WINDOW = int(os.getenv("MONITOR_WINDOW", "200"))
# 1 drifted column out of 19 is 0.053, so 0.05 means "any column drifts" (see README)
THRESHOLD = float(os.getenv("DRIFT_SHARE_THRESHOLD", "0.05"))
REFERENCE_PATH = Path(os.getenv("REFERENCE_PATH", "tests/data/sample_games.csv"))
DEPLOYMENT = "steam-training/retrain"

LATEST_SQL = f"""
    SELECT p.prediction_id, {", ".join("p." + c for c in INPUT_COLUMNS)},
           p.probability, p.label, p.model_version, g.actual_label
    FROM predictions p
    LEFT JOIN ground_truth g ON g.prediction_id = p.prediction_id
    ORDER BY p.created_at DESC
    LIMIT %s
"""

INSERT_SQL = """
    INSERT INTO drift_metrics
        (n_rows, n_drifted, share_drifted, dataset_drift, p_values, pr_auc, f1, model_version)
    VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
"""


def load_latest(conn, window: int = WINDOW) -> pd.DataFrame:
    with conn.cursor() as cur:
        cur.execute(LATEST_SQL, (window,))
        columns = [d.name for d in cur.description]
        return pd.DataFrame(cur.fetchall(), columns=columns)


def trigger_retrain(prefect_url: str = PREFECT_API_URL) -> bool:
    """Start a run of the Prefect retraining deployment. Returns False if it didn't work."""
    if not prefect_url:
        log.warning("PREFECT_API_URL not set, can't start retraining")
        return False
    try:
        url = f"{prefect_url}/deployments/name/{DEPLOYMENT}"
        with urllib.request.urlopen(url, timeout=10) as r:
            deployment_id = json.load(r)["id"]
        request = urllib.request.Request(
            f"{prefect_url}/deployments/{deployment_id}/create_flow_run",
            data=b"{}",
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=10) as r:
            run_id = json.load(r).get("id")
        log.info("Started retraining run %s", run_id)
        return True
    except Exception as exc:
        log.warning("Couldn't start retraining through Prefect: %s", exc)
        return False


def run_once(conn, reference: pd.DataFrame, last_retrain: float | None) -> float | None:
    """One monitoring run. Returns the time of the last retrain trigger."""
    latest = load_latest(conn)
    if not enough_rows(len(latest)):
        log.info("Only %d predictions so far, skipping", len(latest))
        return last_retrain

    result = check_drift(reference, latest[INPUT_COLUMNS])
    pr_auc, f1 = performance(latest["actual_label"], latest["probability"], latest["label"])
    model_version = latest["model_version"].iloc[0]  # newest prediction's model

    with conn.cursor() as cur:
        cur.execute(
            INSERT_SQL,
            (
                result["n_rows"],
                result["n_drifted"],
                result["share_drifted"],
                result["dataset_drift"],
                Jsonb(result["p_values"]),
                pr_auc,
                f1,
                model_version,
            ),
        )
    conn.commit()
    log.info(
        "%d rows, %d/%d columns drifted (%.2f) %s",
        result["n_rows"],
        result["n_drifted"],
        result["n_columns"],
        result["share_drifted"],
        result["drifted_columns"] or "",
    )

    now = time.time()
    if should_retrain(result["share_drifted"], THRESHOLD, last_retrain, now):
        if trigger_retrain():
            return now
    return last_retrain


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if not DATABASE_URL:
        raise SystemExit("DATABASE_URL is not set")
    reference = pd.read_csv(REFERENCE_PATH)[INPUT_COLUMNS]
    log.info("Reference: %d games, checking every %.0fs", len(reference), INTERVAL_SEC)

    last_retrain = None
    while True:
        try:
            with psycopg.connect(DATABASE_URL) as conn:
                last_retrain = run_once(conn, reference, last_retrain)
        except Exception as exc:  # keep the loop alive if Postgres restarts
            log.warning("Monitoring run failed: %s", exc)
        time.sleep(INTERVAL_SEC)


if __name__ == "__main__":
    main()
