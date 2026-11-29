"""Unit tests verifying CI/CD workflows, Dockerfile discovery, and repo tooling configuration."""

from __future__ import annotations

import tomllib
from pathlib import Path

from scripts.discover_dockerfiles import discover_services

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_python_version_file_is_pinned() -> None:
    version = (REPO_ROOT / ".python-version").read_text(encoding="utf-8").strip()
    assert version == "3.13.3"


def test_pyproject_configures_ruff_and_pytest() -> None:
    config = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))

    ruff_cfg = config["tool"]["ruff"]
    assert ruff_cfg["target-version"] == "py313"
    assert "*.ipynb" in ruff_cfg["exclude"]

    pytest_cfg = config["tool"]["pytest"]["ini_options"]
    assert pytest_cfg["testpaths"] == ["tests"]
    assert any(m.startswith("integration:") for m in pytest_cfg["markers"])


def test_requirements_list_core_and_dev_dependencies() -> None:
    req = (REPO_ROOT / "requirements.txt").read_text(encoding="utf-8")
    for pkg in ("numpy", "pandas", "pyarrow", "scikit-learn", "scipy", "matplotlib"):
        assert pkg in req

    req_dev = (REPO_ROOT / "requirements-dev.txt").read_text(encoding="utf-8")
    assert "-r requirements.txt" in req_dev
    assert "pytest" in req_dev
    assert "ruff" in req_dev


def test_ci_workflow_defines_lint_test_and_integration_jobs() -> None:
    workflow = (REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "pull_request:" in workflow
    assert "branches: [main]" in workflow
    assert 'python-version: "3.13.3"' in workflow
    assert "ruff check ." in workflow
    assert "ruff format --check ." in workflow
    assert "pytest -m" in workflow
    assert "integration-test:" in workflow
    assert "postgres:16" in workflow
    assert "packages: write" not in workflow  # PR workflow stays strictly read-only


def test_cd_workflow_targets_ghcr_with_auto_discovery() -> None:
    workflow = (REPO_ROOT / ".github" / "workflows" / "cd.yml").read_text(encoding="utf-8")
    assert "REGISTRY: ghcr.io" in workflow
    assert "workflow_run:" in workflow
    assert 'workflows: ["CI"]' in workflow
    assert "scripts/discover_dockerfiles.py" in workflow
    assert "packages: write" in workflow
    assert "docker/login-action@v3" in workflow
    assert "docker/build-push-action@v6" in workflow


def test_discover_dockerfiles_finds_repo_simulator() -> None:
    services = discover_services(REPO_ROOT)
    by_name = {s["service"]: s for s in services}
    assert "simulator" in by_name
    assert by_name["simulator"] == {
        "service": "simulator",
        "dockerfile": "simulator/Dockerfile",
        "context": ".",
    }


def test_discover_dockerfiles_infers_contexts_and_overrides(tmp_path: Path) -> None:
    # Repo-root context service (copies simulator/ and tests/)
    (tmp_path / "simulator").mkdir()
    (tmp_path / "simulator" / "Dockerfile").write_text(
        "FROM python:3.13-slim\nCOPY simulator/requirements.txt /app/\n",
        encoding="utf-8",
    )

    # Subdirectory context service under docker/mlflow (like PR #7)
    (tmp_path / "docker" / "mlflow").mkdir(parents=True)
    (tmp_path / "docker" / "mlflow" / "Dockerfile").write_text(
        "FROM python:3.13-slim\nRUN pip install mlflow\n",
        encoding="utf-8",
    )

    # Explicit `# build-context:` override
    (tmp_path / "api").mkdir()
    (tmp_path / "api" / "Dockerfile").write_text(
        "# build-context: .\nFROM python:3.13-slim\nCOPY . /app\n",
        encoding="utf-8",
    )

    services = discover_services(tmp_path)
    assert services == [
        {"service": "api", "dockerfile": "api/Dockerfile", "context": "."},
        {"service": "mlflow", "dockerfile": "docker/mlflow/Dockerfile", "context": "docker/mlflow"},
        {"service": "simulator", "dockerfile": "simulator/Dockerfile", "context": "."},
    ]

    filtered = discover_services(tmp_path, service_filter="mlflow")
    assert len(filtered) == 1 and filtered[0]["service"] == "mlflow"


def test_gitignore_excludes_large_data_and_secrets() -> None:
    lines = {
        line.strip()
        for line in (REPO_ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    }
    for pattern in ("*.parquet", "*.csv", ".env", ".venv/"):
        assert pattern in lines
