"""Game payload loading, schema validation, and configurable data-drift transforms."""

from __future__ import annotations

import csv
import json
import random
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

from simulator.config import VALID_PROFILES, parse_bool_flag

# Exact 13-field contract accepted by `api/main.py` (`GameInput`) and `steam_mlops.features`.
INPUT_FIELDS: tuple[str, ...] = (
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
)

FLOAT_FIELDS: tuple[str, ...] = (
    "regular_price",
    "required_age",
    "achievements",
    "n_languages",
    "n_audio_languages",
    "n_screenshots",
)

BOOL_FIELDS: tuple[str, ...] = ("mac", "linux", "has_content_notes")


@dataclass(frozen=True, slots=True)
class GameRecord:
    """One validated API input payload paired with its optional ground-truth label."""

    payload: dict[str, Any]
    actual_label: int | None = None


@dataclass(slots=True)
class DriftState:
    """Mutable drift switch state shared across replay workers and live toggles."""

    enabled: bool = False
    profile: str = "moderate"
    toggles: int = 0
    _last_flag_text: str | None = None

    def set_mode(self, enabled: bool, profile: str | None = None) -> bool:
        """Update drift mode/profile; returns True if the state changed."""
        next_profile = self.profile if profile is None else profile.strip().lower()
        if next_profile not in VALID_PROFILES:
            raise ValueError(f"drift_profile must be one of {VALID_PROFILES}, got {next_profile!r}")
        changed = (enabled != self.enabled) or (next_profile != self.profile)
        if changed:
            self.enabled = enabled
            self.profile = next_profile
            self.toggles += 1
        return changed

    def sync_from_flag_file(self, flag_file: Path | None) -> bool:
        """Reload drift state from a live flag file if present and modified.

        Accepted file formats:
          - ``on`` / ``off``
          - ``on:moderate`` / ``on:severe``
          - JSON: ``{"mode": "on", "profile": "severe"}``
        """
        if flag_file is None or not flag_file.exists():
            return False
        raw = flag_file.read_text(encoding="utf-8").strip()
        if not raw or raw == self._last_flag_text:
            return False
        self._last_flag_text = raw

        if raw.startswith("{"):
            data = json.loads(raw)
            mode = parse_bool_flag(data.get("mode", data.get("enabled", self.enabled)))
            profile = data.get("profile")
            return self.set_mode(mode, profile=profile)

        if ":" in raw:
            mode_part, profile_part = raw.split(":", 1)
            return self.set_mode(parse_bool_flag(mode_part), profile=profile_part)

        return self.set_mode(parse_bool_flag(raw))


def load_games_csv(path: Path) -> list[GameRecord]:
    """Load and validate games from a CSV matching the 13-field API input schema."""
    records: list[GameRecord] = []
    with path.open(encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None:
            raise ValueError(f"CSV file {path} has no header row")
        missing = [f for f in INPUT_FIELDS if f not in reader.fieldnames]
        if missing:
            raise ValueError(f"CSV file {path} is missing required columns: {missing}")

        for idx, row in enumerate(reader, start=1):
            name = (row["name"] or "").strip()
            if not name:
                raise ValueError(f"Row {idx}: 'name' must be non-empty")

            # Validate ISO YYYY-MM-DD date expected by FastAPI `date` field
            parsed_date = date.fromisoformat((row["release_date"] or "").strip())

            payload: dict[str, Any] = {
                "name": name,
                "release_date": parsed_date.isoformat(),
                "genres": (row["genres"] or "").strip(),
                "categories": (row["categories"] or "").strip(),
            }
            for col in FLOAT_FIELDS:
                val = float(row[col])
                if val < 0:
                    raise ValueError(f"Row {idx}: '{col}' must be >= 0, got {val}")
                payload[col] = val
            for col in BOOL_FIELDS:
                payload[col] = parse_bool_flag(row[col])

            raw_label = row.get("lasting")
            label = int(float(raw_label)) if raw_label not in (None, "") else None
            records.append(GameRecord(payload=payload, actual_label=label))

    if not records:
        raise ValueError(f"CSV file {path} contains no game rows")
    return records


def _split_csv_tags(raw: str) -> list[str]:
    return [part.strip() for part in raw.split(",") if part.strip()]


def apply_drift(
    payload: dict[str, Any],
    *,
    profile: str = "moderate",
    rng: random.Random,
) -> dict[str, Any]:
    """Return a drifted copy of a game payload guaranteed to satisfy `GameInput`.

    Profiles align with Evidently's Bonferroni threshold (`p < 0.05 / 19`):
    - ``moderate``: ``regular_price * 3.0`` and 50% of non-Action games tagged ``Action``
      (matches ``steam_mlops.drift.inject_drift``).
    - ``severe``: ``regular_price * 4.0``, 70% non-Action -> ``Action``,
      ``achievements * 2.5``, and ``n_screenshots * 2.0``.
    """
    if profile not in VALID_PROFILES:
        raise ValueError(f"Unknown drift profile: {profile!r}")

    out = dict(payload)
    if profile == "moderate":
        price_factor, action_share = 3.0, 0.50
    else:
        price_factor, action_share = 4.0, 0.70

    out["regular_price"] = round(max(0.0, float(out["regular_price"]) * price_factor), 2)

    genres = _split_csv_tags(str(out.get("genres", "")))
    if "Action" not in genres and rng.random() < action_share:
        genres = ["Action", *genres]
    out["genres"] = ",".join(genres)

    if profile == "severe":
        out["achievements"] = round(max(0.0, float(out["achievements"]) * 2.5), 1)
        out["n_screenshots"] = round(max(0.0, float(out["n_screenshots"]) * 2.0), 1)

    return out
