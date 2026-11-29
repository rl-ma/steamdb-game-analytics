"""Async traffic replay engine and optional zero-restart HTTP control endpoint."""

from __future__ import annotations

import asyncio
import json
import logging
import math
import random
import time
from pathlib import Path
from typing import Any

import httpx

from simulator.config import SimulatorConfig, parse_bool_flag
from simulator.drift import DriftState, GameRecord, apply_drift, load_games_csv
from simulator.writer import (
    DelayedLabelQueue,
    GroundTruthWriter,
    NoOpGroundTruthWriter,
    PostgresGroundTruthWriter,
)

log = logging.getLogger(__name__)

_RETRYABLE_STATUSES = {429, 500, 502, 503, 504}


def _percentile(sorted_values: list[float], pct: float) -> float:
    if not sorted_values:
        return 0.0
    rank = max(0, min(len(sorted_values) - 1, math.ceil(pct * len(sorted_values)) - 1))
    return round(sorted_values[rank], 3)


class ControlServer:
    """Minimal asyncio HTTP server for zero-restart live drift toggling during demos.

    Endpoints:
      - ``GET /health`` -> ``{"status": "ok"}``
      - ``GET /status`` -> current drift mode, profile, and request counters
      - ``POST /drift`` -> body ``{"mode": "on"|"off", "profile": "moderate"|"severe"}``
    """

    def __init__(
        self,
        state: DriftState,
        counters: dict[str, int],
        host: str = "0.0.0.0",
        port: int = 8081,
    ) -> None:
        self._state = state
        self._counters = counters
        self._host = host
        self._port = port
        self._server: asyncio.Server | None = None

    @property
    def port(self) -> int:
        if self._server and self._server.sockets:
            return int(self._server.sockets[0].getsockname()[1])
        return self._port

    async def start(self) -> None:
        self._server = await asyncio.start_server(self._handle_client, self._host, self._port)
        log.info("Control server listening on http://%s:%d", self._host, self.port)

    async def close(self) -> None:
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
            self._server = None

    async def _handle_client(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        try:
            raw_head = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), timeout=5.0)
            lines = raw_head.decode("utf-8", errors="replace").split("\r\n")
            parts = lines[0].split(" ")
            method = parts[0].upper() if len(parts) >= 2 else "GET"
            path = parts[1].split("?", 1)[0] if len(parts) >= 2 else "/"

            headers: dict[str, str] = {}
            for line in lines[1:]:
                if ":" in line:
                    k, v = line.split(":", 1)
                    headers[k.strip().lower()] = v.strip()

            content_len = int(headers.get("content-length", "0"))
            body = (
                await asyncio.wait_for(reader.readexactly(content_len), timeout=5.0)
                if content_len
                else b""
            )

            status, payload = self._dispatch(method, path, body)
        except Exception as exc:
            status, payload = 400, {"error": str(exc)}

        encoded = json.dumps(payload).encode("utf-8")
        reason = {200: "OK", 400: "Bad Request", 404: "Not Found"}.get(status, "Error")
        response = (
            f"HTTP/1.1 {status} {reason}\r\n"
            "Content-Type: application/json\r\n"
            f"Content-Length: {len(encoded)}\r\n"
            "Connection: close\r\n\r\n"
        ).encode("utf-8") + encoded
        writer.write(response)
        await writer.drain()
        writer.close()
        await writer.wait_closed()

    def _dispatch(self, method: str, path: str, body: bytes) -> tuple[int, dict[str, Any]]:
        if method == "GET" and path == "/health":
            return 200, {"status": "ok"}
        if method == "GET" and path == "/status":
            return 200, {
                "drift": "on" if self._state.enabled else "off",
                "profile": self._state.profile,
                "toggles": self._state.toggles,
                **self._counters,
            }
        if method == "POST" and path == "/drift":
            data = json.loads(body.decode("utf-8")) if body else {}
            if "mode" not in data and "enabled" not in data:
                return 400, {"error": "Provide 'mode' ('on'|'off') or 'enabled' (bool)"}
            enabled = parse_bool_flag(data["mode"] if "mode" in data else data["enabled"])
            profile = data.get("profile")
            self._state.set_mode(enabled, profile=profile)
            return 200, {
                "drift": "on" if self._state.enabled else "off",
                "profile": self._state.profile,
                "toggles": self._state.toggles,
            }
        return 404, {"error": f"Unknown endpoint {method} {path}"}


async def wait_for_health(client: httpx.AsyncClient, timeout_sec: float) -> None:
    """Poll GET /health with exponential backoff until the API returns HTTP 200."""
    deadline = time.monotonic() + timeout_sec
    backoff = 0.5
    while True:
        try:
            resp = await client.get("/health")
            if resp.status_code == 200:
                return
        except httpx.HTTPError:
            pass
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(f"API did not become healthy within {timeout_sec:.1f}s")
        await asyncio.sleep(min(backoff, remaining))
        backoff = min(backoff * 2.0, 5.0)


async def _post_with_retry(
    client: httpx.AsyncClient,
    payload: dict[str, Any],
    max_retries: int,
) -> tuple[httpx.Response | None, int, float]:
    """Send POST /predict retrying transient 429/5xx and transport errors (fail-fast on 422)."""
    retries = 0
    backoff = 0.05
    t0 = time.perf_counter()
    for attempt in range(max_retries + 1):
        try:
            resp = await client.post("/predict", json=payload)
            if resp.status_code not in _RETRYABLE_STATUSES or attempt == max_retries:
                return resp, retries, (time.perf_counter() - t0) * 1000.0
        except httpx.HTTPError as exc:
            if attempt == max_retries:
                log.warning("POST /predict transport failure after %d retries: %s", retries, exc)
                return None, retries, (time.perf_counter() - t0) * 1000.0
        retries += 1
        await asyncio.sleep(backoff)
        backoff = min(backoff * 2.0, 1.0)
    return None, retries, (time.perf_counter() - t0) * 1000.0


async def run_simulation(
    config: SimulatorConfig,
    *,
    state: DriftState | None = None,
    writer: GroundTruthWriter | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
    stop_event: asyncio.Event | None = None,
    capture_payloads: bool = False,
    dump_payloads: Path | None = None,
) -> dict[str, Any]:
    """Replay games against POST /predict and optionally log ground-truth labels."""
    records: list[GameRecord] = load_games_csv(config.data_path)
    drift_state = state or DriftState(enabled=config.drift, profile=config.drift_profile)
    stop = stop_event or asyncio.Event()

    if writer is None:
        if config.database_url:
            writer = PostgresGroundTruthWriter(config.database_url, table=config.ground_truth_table)
        else:
            writer = NoOpGroundTruthWriter()

    label_queue = DelayedLabelQueue(writer=writer, delay_sec=config.label_delay_sec)
    label_queue.start()

    counters: dict[str, int] = {
        "sent": 0,
        "succeeded": 0,
        "failed": 0,
        "retried": 0,
        "labels_skipped_no_id": 0,
    }
    latencies_ms: list[float] = []
    sent_payloads: list[dict[str, Any]] = []
    should_capture = capture_payloads or (dump_payloads is not None)

    control_server: ControlServer | None = None
    if config.control_port > 0:
        control_server = ControlServer(
            state=drift_state,
            counters=counters,
            host=config.control_host,
            port=config.control_port,
        )
        await control_server.start()

    limits = httpx.Limits(
        max_connections=max(10, config.concurrency * 2),
        max_keepalive_connections=max(10, config.concurrency),
    )
    semaphore = asyncio.Semaphore(config.concurrency)
    rng = random.Random(config.seed)
    tasks: set[asyncio.Task[None]] = set()
    started = time.perf_counter()

    try:
        async with httpx.AsyncClient(
            base_url=config.api_url,
            timeout=config.request_timeout_sec,
            limits=limits,
            transport=transport,
        ) as client:
            if config.wait_for_api:
                await wait_for_health(client, timeout_sec=config.health_timeout_sec)

            async def _send_one(record: GameRecord, payload: dict[str, Any]) -> None:
                try:
                    resp, retries, latency_ms = await _post_with_retry(
                        client, payload, max_retries=config.max_retries
                    )
                    counters["sent"] += 1
                    counters["retried"] += retries
                    latencies_ms.append(latency_ms)

                    if resp is not None and 200 <= resp.status_code < 300:
                        counters["succeeded"] += 1
                        body = resp.json()
                        pred_id = body.get("prediction_id") if isinstance(body, dict) else None
                        if pred_id is not None and record.actual_label is not None:
                            await label_queue.enqueue(str(pred_id), record.actual_label)
                        elif record.actual_label is not None:
                            counters["labels_skipped_no_id"] += 1
                    else:
                        counters["failed"] += 1
                finally:
                    semaphore.release()

            idx = 0
            while not stop.is_set():
                if config.count > 0 and idx >= config.count:
                    break
                drift_state.sync_from_flag_file(config.drift_flag_file)

                record = records[idx % len(records)]
                payload = (
                    apply_drift(record.payload, profile=drift_state.profile, rng=rng)
                    if drift_state.enabled
                    else dict(record.payload)
                )
                if should_capture:
                    sent_payloads.append(payload)

                await semaphore.acquire()
                task = asyncio.create_task(_send_one(record, payload))
                tasks.add(task)
                task.add_done_callback(tasks.discard)
                idx += 1

                if config.interval_sec > 0 and (config.count == 0 or idx < config.count):
                    try:
                        await asyncio.wait_for(stop.wait(), timeout=config.interval_sec)
                    except TimeoutError:
                        pass

            if tasks:
                await asyncio.gather(*tasks)
    finally:
        await label_queue.flush_and_close()
        if control_server is not None:
            await control_server.close()

    elapsed = max(time.perf_counter() - started, 1e-6)
    latencies_ms.sort()

    if dump_payloads is not None:
        dump_path = Path(dump_payloads)
        dump_path.parent.mkdir(parents=True, exist_ok=True)
        dump_path.write_text(json.dumps(sent_payloads, indent=2), encoding="utf-8")

    return {
        **counters,
        "elapsed_sec": round(elapsed, 4),
        "rps": round(counters["sent"] / elapsed, 2),
        "p50_ms": _percentile(latencies_ms, 0.50),
        "p95_ms": _percentile(latencies_ms, 0.95),
        "labels_queued": label_queue.queued,
        "labels_written": label_queue.written,
        "drift_enabled": drift_state.enabled,
        "drift_profile": drift_state.profile,
        "toggles": drift_state.toggles,
        "payloads": sent_payloads if capture_payloads else [],
    }


def run_simulation_sync(config: SimulatorConfig, **kwargs: Any) -> dict[str, Any]:
    """Synchronous convenience wrapper around :func:`run_simulation`."""
    return asyncio.run(run_simulation(config, **kwargs))
