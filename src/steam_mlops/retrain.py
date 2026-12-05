"""Start a retraining run through Prefect's REST API (standard library only).

Monitoring calls `trigger_retraining()` when drift crosses the threshold. From a terminal:
    PREFECT_API_URL=http://localhost:4200/api python -m steam_mlops.retrain --reason demo
"""

from __future__ import annotations

import argparse
import json
import os
import urllib.request

FLOW_NAME = "steam-training"
DEPLOYMENT_NAME = "retrain"


def _request(url: str, payload: dict | None = None, timeout: float = 10.0) -> dict:
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(
        url,
        data=data,
        method="GET" if payload is None else "POST",
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 - internal URL
        return json.loads(resp.read().decode() or "{}")


def trigger_retraining(api_url: str | None = None, reason: str = "drift") -> str:
    """Create a flow run of `steam-training/retrain` and return its id."""
    base = (api_url or os.getenv("PREFECT_API_URL", "http://prefect:4200/api")).rstrip("/")
    deployment = _request(f"{base}/deployments/name/{FLOW_NAME}/{DEPLOYMENT_NAME}")
    run = _request(
        f"{base}/deployments/{deployment['id']}/create_flow_run",
        {"parameters": {"reason": reason}},
    )
    return str(run["id"])


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Start a retraining run in Prefect.")
    parser.add_argument(
        "--api-url", default=None, help="Prefect API URL (default: PREFECT_API_URL)"
    )
    parser.add_argument("--reason", default="manual", help="why the run is started")
    args = parser.parse_args(argv)
    print(f"Started retraining run {trigger_retraining(args.api_url, args.reason)}")


if __name__ == "__main__":
    main()
