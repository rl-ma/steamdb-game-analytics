"""Unit and contract tests for the traffic simulator."""

from __future__ import annotations

import asyncio
import json
import random
from pathlib import Path

import httpx
import pandas as pd
import pytest
from scipy.stats import chi2_contingency, ks_2samp

from simulator.config import SimulatorConfig, parse_bool_flag
from simulator.drift import INPUT_FIELDS, DriftState, apply_drift, load_games_csv
from simulator.runner import ControlServer, run_simulation, run_simulation_sync
from simulator.writer import MemoryGroundTruthWriter

SAMPLE_CSV = Path(__file__).parent / "data" / "sample_games.csv"
TRACKED_GENRES = (
    "Action",
    "Adventure",
    "Casual",
    "Indie",
    "RPG",
    "Simulation",
    "Strategy",
    "Free To Play",
)


def _check_bonferroni_drift(ref_df: pd.DataFrame, cur_df: pd.DataFrame) -> list[str]:
    """Check KS (numerical) + chi-square (categorical) at Bonferroni alpha = 0.05 / 19."""
    alpha = 0.05 / 19

    def _split(v: str) -> list[str]:
        return [p.strip() for p in str(v).split(",") if p.strip()]

    def _extract(df: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=df.index)
        for col in (
            "regular_price",
            "required_age",
            "achievements",
            "n_languages",
            "n_audio_languages",
            "n_screenshots",
        ):
            out[col] = pd.to_numeric(df[col], errors="coerce")
        genres = df["genres"].map(_split)
        out["n_genres"] = genres.map(len)
        out["n_categories"] = df["categories"].map(_split).map(len)
        for col in ("mac", "linux", "has_content_notes"):
            out[col] = df[col].astype(int).astype(str)
        for g in TRACKED_GENRES:
            out[f"genre_{g}"] = genres.map(lambda xs, g=g: str(int(g in xs)))
        return out

    ref, cur = _extract(ref_df), _extract(cur_df)
    drifted: list[str] = []
    for col in (
        "regular_price",
        "required_age",
        "achievements",
        "n_languages",
        "n_audio_languages",
        "n_screenshots",
        "n_genres",
        "n_categories",
    ):
        _, p = ks_2samp(ref[col].dropna(), cur[col].dropna())
        if p < alpha:
            drifted.append(col)
    for col in ("mac", "linux", "has_content_notes", *(f"genre_{g}" for g in TRACKED_GENRES)):
        cats = sorted(set(ref[col].unique()) | set(cur[col].unique()))
        if len(cats) < 2:
            continue
        _, p, _, _ = chi2_contingency(
            [[int((ref[col] == c).sum()) for c in cats], [int((cur[col] == c).sum()) for c in cats]]
        )
        if p < alpha:
            drifted.append(col)
    return sorted(drifted)


def test_parse_bool_flag_and_config_env(monkeypatch: pytest.MonkeyPatch) -> None:
    assert parse_bool_flag("on") is True
    assert parse_bool_flag("off") is False
    with pytest.raises(ValueError):
        parse_bool_flag("maybe")

    monkeypatch.setenv("API_URL", "http://api:8000/")
    monkeypatch.setenv("DRIFT", "on")
    monkeypatch.setenv("DRIFT_PROFILE", "severe")
    monkeypatch.setenv("CONCURRENCY", "6")
    monkeypatch.setenv("MAX_REQUESTS", "25")

    cfg = SimulatorConfig.from_env()
    assert cfg.api_url == "http://api:8000"
    assert cfg.drift is True
    assert cfg.drift_profile == "severe"
    assert cfg.concurrency == 6
    assert cfg.count == 25


def test_load_games_csv_validates_all_13_fields() -> None:
    records = load_games_csv(SAMPLE_CSV)
    assert len(records) == 300
    first = records[0]
    assert set(first.payload.keys()) == set(INPUT_FIELDS)
    assert isinstance(first.payload["mac"], bool)
    assert first.actual_label in (0, 1)


def test_apply_drift_is_non_mutating_and_triggers_statistical_drift() -> None:
    records = load_games_csv(SAMPLE_CSV)
    original = dict(records[0].payload)

    mod_rng = random.Random(42)
    mod_payloads = [apply_drift(r.payload, profile="moderate", rng=mod_rng) for r in records[:100]]
    assert records[0].payload == original  # original record untouched

    sev_rng = random.Random(42)
    sev_payloads = [apply_drift(r.payload, profile="severe", rng=sev_rng) for r in records[:100]]

    ref_df = pd.read_csv(SAMPLE_CSV)
    normal_drifted = _check_bonferroni_drift(
        ref_df, pd.DataFrame([r.payload for r in records[:100]])
    )
    mod_drifted = _check_bonferroni_drift(ref_df, pd.DataFrame(mod_payloads))
    sev_drifted = _check_bonferroni_drift(ref_df, pd.DataFrame(sev_payloads))

    assert normal_drifted == []
    assert "regular_price" in mod_drifted and "genre_Action" in mod_drifted
    assert {"regular_price", "genre_Action", "achievements", "n_screenshots"} <= set(sev_drifted)


def test_replay_retries_transient_503_and_writes_delayed_ground_truth() -> None:
    calls = {"predict": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        if request.url.path == "/predict":
            calls["predict"] += 1
            if calls["predict"] in (3, 7):
                return httpx.Response(503, json={"detail": "transient error"})
            return httpx.Response(
                200,
                json={
                    "prediction_id": f"pred-{calls['predict']}",
                    "probability": 0.42,
                    "prediction": True,
                    "model_ready": True,
                },
            )
        return httpx.Response(404)

    writer = MemoryGroundTruthWriter()
    cfg = SimulatorConfig(
        api_url="http://test-api",
        data_path=SAMPLE_CSV,
        count=10,
        interval_sec=0.0,
        concurrency=4,
        drift=True,
        label_delay_sec=0.02,
        max_retries=2,
    )
    summary = run_simulation_sync(
        cfg,
        writer=writer,
        transport=httpx.MockTransport(handler),
        capture_payloads=True,
    )

    assert summary["sent"] == 10
    assert summary["succeeded"] == 10
    assert summary["failed"] == 0
    assert summary["retried"] == 2
    assert summary["labels_written"] == 10
    assert len(writer.records) == 10
    assert len(summary["payloads"]) == 10


def test_replay_skips_ground_truth_gracefully_without_prediction_id_and_fails_fast_on_422() -> None:
    calls = {"predict": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        calls["predict"] += 1
        if calls["predict"] == 1:
            return httpx.Response(422, json={"detail": "bad payload"})
        return httpx.Response(
            200, json={"probability": 0.5, "prediction": True, "model_ready": False}
        )

    writer = MemoryGroundTruthWriter()
    cfg = SimulatorConfig(
        api_url="http://test-api",
        data_path=SAMPLE_CSV,
        count=5,
        interval_sec=0.0,
        concurrency=1,
        max_retries=3,
    )
    summary = run_simulation_sync(cfg, writer=writer, transport=httpx.MockTransport(handler))

    assert summary["sent"] == 5
    assert summary["failed"] == 1
    assert summary["retried"] == 0  # 422 must fail fast without retrying
    assert summary["succeeded"] == 4
    assert summary["labels_written"] == 0
    assert summary["labels_skipped_no_id"] == 4
    assert writer.records == []


def test_flag_file_and_control_server_live_toggle(tmp_path: Path) -> None:
    flag = tmp_path / "drift.flag"
    state = DriftState(enabled=False, profile="moderate")

    flag.write_text("on:severe\n", encoding="utf-8")
    assert state.sync_from_flag_file(flag) is True
    assert state.enabled is True and state.profile == "severe" and state.toggles == 1

    # Unchanged file is a no-op
    assert state.sync_from_flag_file(flag) is False

    flag.write_text(json.dumps({"mode": "off"}), encoding="utf-8")
    assert state.sync_from_flag_file(flag) is True
    assert state.enabled is False and state.toggles == 2

    async def _exercise_http() -> None:
        ctrl = ControlServer(state=state, counters={"sent": 5}, host="127.0.0.1", port=0)
        await ctrl.start()
        try:
            async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{ctrl.port}") as client:
                resp = await client.post("/drift", json={"mode": "on", "profile": "moderate"})
                assert resp.status_code == 200
                assert resp.json()["drift"] == "on"
                status = await client.get("/status")
                assert status.status_code == 200
                assert status.json()["profile"] == "moderate"
                assert status.json()["sent"] == 5
        finally:
            await ctrl.close()

    asyncio.run(_exercise_http())


def test_contract_against_real_fastapi_app() -> None:
    pytest.importorskip("fastapi")
    from api.main import app

    async def _run() -> dict:
        cfg = SimulatorConfig(
            api_url="http://test-api",
            data_path=SAMPLE_CSV,
            count=30,
            interval_sec=0.0,
            concurrency=5,
            drift=True,
            drift_profile="severe",
        )
        return await run_simulation(cfg, transport=httpx.ASGITransport(app=app))

    summary = asyncio.run(_run())
    assert summary["sent"] == 30
    assert summary["succeeded"] == 30
    assert summary["failed"] == 0
