"""Unit tests for the Prefect training flow and the retraining trigger (no servers needed)."""

import json

import pytest

from steam_mlops import flow, retrain


def test_flow_runs_the_three_steps_in_order(monkeypatch):
    calls = []
    monkeypatch.setattr(flow, "prepare_data_task", lambda: calls.append("prepare") or {"X": 1})
    monkeypatch.setattr(
        flow, "train_candidates_task", lambda prepared: calls.append("train") or ["results"]
    )
    registered = {"name": "steam-staying-power", "version": "2", "candidate": "rf"}
    monkeypatch.setattr(
        flow, "register_best_task", lambda results: calls.append("register") or registered
    )

    assert flow.training_flow.fn(reason="test") == registered
    assert calls == ["prepare", "train", "register"]


def test_flow_and_deployment_names_match_the_contract():
    assert flow.training_flow.name == "steam-training"
    assert (flow.FLOW_NAME, flow.DEPLOYMENT_NAME) == (retrain.FLOW_NAME, retrain.DEPLOYMENT_NAME)


class _Version:
    version = 3


class _Client:
    def __init__(self, has_champion: bool):
        self.has_champion = has_champion

    def get_model_version_by_alias(self, name, alias):
        if not self.has_champion:
            raise RuntimeError("alias not found")
        return _Version()


@pytest.mark.parametrize("has_champion, expected", [(True, "3"), (False, None)])
def test_champion_version(has_champion, expected):
    assert flow.champion_version(_Client(has_champion)) == expected


def test_trigger_retraining_calls_prefect_api(monkeypatch):
    seen = []

    class _Resp:
        def __init__(self, body):
            self.body = body

        def read(self):
            return json.dumps(self.body).encode()

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    def fake_urlopen(req, timeout):
        seen.append((req.get_method(), req.full_url, req.data))
        if req.full_url.endswith("/deployments/name/steam-training/retrain"):
            return _Resp({"id": "dep-1"})
        return _Resp({"id": "run-42"})

    monkeypatch.setattr(retrain.urllib.request, "urlopen", fake_urlopen)

    run_id = retrain.trigger_retraining("http://prefect:4200/api/", reason="drift")

    assert run_id == "run-42"
    assert seen[0][:2] == ("GET", "http://prefect:4200/api/deployments/name/steam-training/retrain")
    assert seen[1][:2] == ("POST", "http://prefect:4200/api/deployments/dep-1/create_flow_run")
    assert json.loads(seen[1][2]) == {"parameters": {"reason": "drift"}}
