"""Configuration for the traffic simulator (environment variables + CLI defaults)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

VALID_PROFILES = ("moderate", "severe")


def parse_bool_flag(value: bool | str) -> bool:
    """Parse common truthy/falsy flag strings such as 'on'/'off' or 'true'/'false'."""
    if isinstance(value, bool):
        return value
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off", ""}:
        return False
    raise ValueError(f"Invalid boolean flag value: {value!r}")


@dataclass(slots=True)
class SimulatorConfig:
    """Runtime settings for replaying games against the model API."""

    api_url: str = "http://api:8000"
    data_path: Path = Path("tests/data/sample_games.csv")
    count: int = 0  # 0 = loop continuously until SIGINT/SIGTERM
    interval_sec: float = 1.0  # 0 = burst as fast as concurrency allows
    concurrency: int = 4
    drift: bool = False
    drift_profile: str = "moderate"
    drift_flag_file: Path | None = None
    control_port: int = 0  # 0 = disabled (matches README `port: none`)
    control_host: str = "0.0.0.0"
    database_url: str | None = None
    ground_truth_table: str = "ground_truth"
    label_delay_sec: float = 0.0
    seed: int = 42
    request_timeout_sec: float = 10.0
    max_retries: int = 2
    wait_for_api: bool = True
    health_timeout_sec: float = 60.0

    def __post_init__(self) -> None:
        self.api_url = self.api_url.rstrip("/")
        self.data_path = Path(self.data_path)
        if isinstance(self.drift, str):
            self.drift = parse_bool_flag(self.drift)
        if self.drift_flag_file is not None:
            self.drift_flag_file = Path(self.drift_flag_file)
        if self.drift_profile not in VALID_PROFILES:
            raise ValueError(
                f"drift_profile must be one of {VALID_PROFILES}, got {self.drift_profile!r}"
            )
        if self.concurrency < 1:
            raise ValueError("concurrency must be >= 1")
        if self.count < 0:
            raise ValueError("count must be >= 0")
        if self.interval_sec < 0:
            raise ValueError("interval_sec must be >= 0")
        if self.label_delay_sec < 0:
            raise ValueError("label_delay_sec must be >= 0")
        if self.max_retries < 0:
            raise ValueError("max_retries must be >= 0")

    @classmethod
    def from_env(cls) -> SimulatorConfig:
        """Build configuration from environment variables."""
        flag_file_raw = os.getenv("DRIFT_FLAG_FILE", "").strip()
        db_url_raw = os.getenv("DATABASE_URL", "").strip()
        return cls(
            api_url=os.getenv("API_URL", "http://api:8000"),
            data_path=Path(os.getenv("DATA_PATH", "tests/data/sample_games.csv")),
            count=int(os.getenv("MAX_REQUESTS", "0")),
            interval_sec=float(os.getenv("INTERVAL_SEC", "1.0")),
            concurrency=int(os.getenv("CONCURRENCY", "4")),
            drift=parse_bool_flag(os.getenv("DRIFT", "off")),
            drift_profile=os.getenv("DRIFT_PROFILE", "moderate").strip().lower(),
            drift_flag_file=Path(flag_file_raw) if flag_file_raw else None,
            control_port=int(os.getenv("CONTROL_PORT", "0")),
            control_host=os.getenv("CONTROL_HOST", "0.0.0.0"),
            database_url=db_url_raw or None,
            ground_truth_table=os.getenv("GROUND_TRUTH_TABLE", "ground_truth"),
            label_delay_sec=float(os.getenv("LABEL_DELAY_SEC", "0.0")),
            seed=int(os.getenv("SIMULATOR_SEED", "42")),
            request_timeout_sec=float(os.getenv("REQUEST_TIMEOUT_SEC", "10.0")),
            max_retries=int(os.getenv("MAX_RETRIES", "2")),
            wait_for_api=parse_bool_flag(os.getenv("WAIT_FOR_API", "true")),
            health_timeout_sec=float(os.getenv("HEALTH_TIMEOUT_SEC", "60.0")),
        )
