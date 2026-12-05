"""End-to-end integration tests across the FastAPI service, traffic simulator, and PostgreSQL."""

from __future__ import annotations

import asyncio
import json
import os
import socket
import subprocess
import sys
import time
import uuid
from collections.abc import Iterator
from pathlib import Path

import httpx
import pytest
from prometheus_client.parser import text_string_to_metric_families

from simulator.writer import DelayedLabelQueue, PostgresGroundTruthWriter

pytestmark = pytest.mark.integration

REPO_ROOT = Path(__file__).resolve().parents[2]
SAMPLE_CSV = REPO_ROOT / "tests" / "data" / "sample_games.csv"


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _wait_for_health(base_url: str, timeout_sec: float = 20.0) -> None:
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        try:
            resp = httpx.get(f"{base_url}/health", timeout=2.0)
            if resp.status_code == 200:
                return
        except httpx.HTTPError:
            pass
        time.sleep(0.2)
    raise TimeoutError(f"API at {base_url} did not become healthy within {timeout_sec}s")


def _parse_counter(metrics_text: str, metric_name: str, labels: dict[str, str]) -> float:
    total = 0.0
    for family in text_string_to_metric_families(metrics_text):
        for sample in family.samples:
            if sample.name == metric_name and all(
                sample.labels.get(k) == v for k, v in labels.items()
            ):
                total += float(sample.value)
    return total


@pytest.fixture(scope="session")
def api_base_url() -> Iterator[str]:
    """Use EXTERNAL INTEGRATION_API_URL if provided; otherwise launch live uvicorn api.main:app."""
    external = os.getenv("INTEGRATION_API_URL", "").strip().rstrip("/")
    if external:
        _wait_for_health(external)
        yield external
        return

    port = _free_port()
    base_url = f"http://127.0.0.1:{port}"
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "api.main:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--log-level",
            "warning",
        ],
        cwd=str(REPO_ROOT),
    )
    try:
        _wait_for_health(base_url)
        yield base_url
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


def test_health_endpoint(api_base_url: str) -> None:
    resp = httpx.get(f"{api_base_url}/health", timeout=5.0)
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert "model_ready" in body


def test_predict_and_prometheus_metrics(api_base_url: str) -> None:
    before = httpx.get(f"{api_base_url}/metrics", timeout=5.0).text
    ok_before = _parse_counter(
        before,
        "api_requests_total",
        {"method": "POST", "endpoint": "/predict", "status": "200"},
    )
    err_before = _parse_counter(before, "api_errors_total", {"endpoint": "/predict"})

    valid_payload = {
        "name": "Integration Tactics II",
        "release_date": "2022-05-12",
        "regular_price": 24.99,
        "required_age": 0.0,
        "achievements": 40.0,
        "n_languages": 8.0,
        "n_audio_languages": 1.0,
        "n_screenshots": 12.0,
        "mac": True,
        "linux": False,
        "has_content_notes": False,
        "genres": "Strategy,Indie",
        "categories": "Single-player,Online PvP",
    }
    ok_resp = httpx.post(f"{api_base_url}/predict", json=valid_payload, timeout=5.0)
    assert ok_resp.status_code == 200
    pred = ok_resp.json()
    assert 0.0 <= pred["probability"] <= 1.0
    assert isinstance(pred["prediction"], bool)

    bad_payload = {**valid_payload, "regular_price": -5.0}
    bad_resp = httpx.post(f"{api_base_url}/predict", json=bad_payload, timeout=5.0)
    assert bad_resp.status_code == 422

    after = httpx.get(f"{api_base_url}/metrics", timeout=5.0).text
    ok_after = _parse_counter(
        after,
        "api_requests_total",
        {"method": "POST", "endpoint": "/predict", "status": "200"},
    )
    err_after = _parse_counter(after, "api_errors_total", {"endpoint": "/predict"})
    assert ok_after >= ok_before + 1.0
    assert err_after >= err_before + 1.0


def _run_simulator_cmd(
    *,
    api_url: str,
    drift: str,
    count: int,
    dump_dir: Path,
    dump_name: str,
    database_url: str | None = None,
) -> tuple[dict, list[dict]]:
    """Run built simulator Docker image if INTEGRATION_SIMULATOR_IMAGE is set, else local CLI."""
    image = os.getenv("INTEGRATION_SIMULATOR_IMAGE", "").strip()
    dump_file = dump_dir / dump_name

    if image:
        dump_dir.chmod(0o777)
        cmd = [
            "docker",
            "run",
            "--rm",
            "--network",
            "host",
            "-v",
            f"{dump_dir}:/tmp/out",
            "-e",
            f"API_URL={api_url}",
            "-e",
            f"DRIFT={drift}",
            "-e",
            f"MAX_REQUESTS={count}",
            "-e",
            "INTERVAL_SEC=0",
            "-e",
            "CONCURRENCY=4",
        ]
        if database_url:
            cmd.extend(["-e", f"DATABASE_URL={database_url}"])
        cmd.extend([image, "--dump-payloads", f"/tmp/out/{dump_name}"])
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=60)
    else:
        env = os.environ.copy()
        env.update(
            {
                "API_URL": api_url,
                "DATA_PATH": str(SAMPLE_CSV),
                "DRIFT": drift,
                "MAX_REQUESTS": str(count),
                "INTERVAL_SEC": "0",
                "CONCURRENCY": "4",
            }
        )
        if database_url:
            env["DATABASE_URL"] = database_url
        cmd = [sys.executable, "-m", "simulator", "--dump-payloads", str(dump_file)]
        proc = subprocess.run(
            cmd,
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=False,
            timeout=60,
        )

    assert proc.returncode == 0, (
        f"Simulator failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    summary = json.loads(proc.stdout)
    payloads = json.loads(dump_file.read_text(encoding="utf-8"))
    return summary, payloads


def test_simulator_e2e_normal_and_drift(api_base_url: str, tmp_path: Path) -> None:
    normal_summary, normal_payloads = _run_simulator_cmd(
        api_url=api_base_url,
        drift="off",
        count=30,
        dump_dir=tmp_path,
        dump_name="normal.json",
    )
    drifted_summary, drifted_payloads = _run_simulator_cmd(
        api_url=api_base_url,
        drift="on",
        count=30,
        dump_dir=tmp_path,
        dump_name="drifted.json",
    )

    assert normal_summary["sent"] == 30 and normal_summary["succeeded"] == 30
    assert normal_summary["failed"] == 0 and normal_summary["drift_enabled"] is False

    assert drifted_summary["sent"] == 30 and drifted_summary["succeeded"] == 30
    assert drifted_summary["failed"] == 0 and drifted_summary["drift_enabled"] is True

    mean_normal = sum(p["regular_price"] for p in normal_payloads) / len(normal_payloads)
    mean_drifted = sum(p["regular_price"] for p in drifted_payloads) / len(drifted_payloads)
    assert mean_drifted >= mean_normal * 2.5


def test_postgres_ground_truth_roundtrip(api_base_url: str, tmp_path: Path) -> None:
    db_url = (os.getenv("INTEGRATION_DATABASE_URL") or os.getenv("DATABASE_URL") or "").strip()
    if not db_url:
        pytest.skip("INTEGRATION_DATABASE_URL / DATABASE_URL not set")

    psycopg = pytest.importorskip("psycopg")

    with psycopg.connect(db_url, autocommit=True) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS ground_truth (
                prediction_id TEXT PRIMARY KEY,
                actual_label INTEGER NOT NULL,
                recorded_at TIMESTAMPTZ NOT NULL
            )
            """
        )

    # Verify PostgresGroundTruthWriter + DelayedLabelQueue end-to-end against real Postgres 16
    pred_id = f"ci-e2e-{uuid.uuid4().hex[:12]}"

    async def _write_label() -> None:
        writer = PostgresGroundTruthWriter(db_url, table="ground_truth")
        queue = DelayedLabelQueue(writer=writer, delay_sec=0.02)
        queue.start()
        await queue.enqueue(pred_id, 1)
        await queue.flush_and_close()

    asyncio.run(_write_label())

    with psycopg.connect(db_url, autocommit=True) as conn:
        row = conn.execute(
            "SELECT prediction_id, actual_label FROM ground_truth WHERE prediction_id = %s",
            (pred_id,),
        ).fetchone()
    assert row == (pred_id, 1)

    # Also exercise simulator with DATABASE_URL configured; once API returns prediction_id,
    # simulator-written labels are verified automatically.
    summary, _ = _run_simulator_cmd(
        api_url=api_base_url,
        drift="off",
        count=5,
        dump_dir=tmp_path,
        dump_name="db_check.json",
        database_url=db_url,
    )
    assert summary["succeeded"] == 5
    assert summary["labels_written"] + summary["labels_skipped_no_id"] == 5
