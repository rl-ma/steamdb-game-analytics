"""Ground-truth label writers and optional delayed-arrival queue."""

from __future__ import annotations

import asyncio
import logging
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Protocol

log = logging.getLogger(__name__)

_TABLE_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


@dataclass(frozen=True, slots=True)
class GroundTruthRecord:
    """A single ground-truth label linked to an API prediction."""

    prediction_id: str
    actual_label: int
    recorded_at: datetime


class GroundTruthWriter(Protocol):
    """Async persistence contract for writing true labels."""

    async def write(self, record: GroundTruthRecord) -> None: ...

    async def close(self) -> None: ...


class NoOpGroundTruthWriter:
    """Writer used when DATABASE_URL is not configured."""

    async def write(self, record: GroundTruthRecord) -> None:
        return None

    async def close(self) -> None:
        return None


class MemoryGroundTruthWriter:
    """In-memory writer for deterministic unit tests."""

    def __init__(self) -> None:
        self.records: list[GroundTruthRecord] = []

    async def write(self, record: GroundTruthRecord) -> None:
        self.records.append(record)

    async def close(self) -> None:
        return None


class PostgresGroundTruthWriter:
    """Writes `(prediction_id, actual_label, recorded_at)` rows via psycopg v3.

    Imports ``psycopg`` lazily so the simulator runs cleanly even without Postgres
    drivers installed when DATABASE_URL is unused.
    """

    def __init__(self, database_url: str, table: str = "ground_truth") -> None:
        if not _TABLE_NAME_RE.match(table):
            raise ValueError(f"Invalid SQL table identifier: {table!r}")
        self._database_url = database_url
        self._table = table
        self._conn = None
        self._lock = asyncio.Lock()

    async def _ensure_connected(self):
        if self._conn is not None and not self._conn.closed:
            return self._conn
        import psycopg

        self._conn = await psycopg.AsyncConnection.connect(self._database_url, autocommit=True)
        return self._conn

    async def write(self, record: GroundTruthRecord) -> None:
        sql = (
            f"INSERT INTO {self._table} (prediction_id, actual_label, recorded_at) "
            "VALUES (%s, %s, %s)"
        )
        async with self._lock:
            try:
                conn = await self._ensure_connected()
                await conn.execute(
                    sql,
                    (record.prediction_id, record.actual_label, record.recorded_at),
                )
            except Exception as exc:
                log.warning(
                    "Failed to write ground_truth for prediction_id=%s: %s",
                    record.prediction_id,
                    exc,
                )
                if self._conn is not None:
                    try:
                        await self._conn.close()
                    except Exception:
                        pass
                    self._conn = None

    async def close(self) -> None:
        if self._conn is not None and not self._conn.closed:
            await self._conn.close()
            self._conn = None


class DelayedLabelQueue:
    """Simulates realistic delayed arrival of ground-truth labels after predictions."""

    def __init__(self, writer: GroundTruthWriter, delay_sec: float = 0.0) -> None:
        self._writer = writer
        self._delay_sec = delay_sec
        self._queue: asyncio.Queue[tuple[float, GroundTruthRecord] | None] = asyncio.Queue()
        self._worker: asyncio.Task[None] | None = None
        self.queued: int = 0
        self.written: int = 0

    def start(self) -> None:
        if self._delay_sec > 0 and self._worker is None:
            self._worker = asyncio.create_task(self._drain_loop())

    async def enqueue(self, prediction_id: str, actual_label: int) -> None:
        record = GroundTruthRecord(
            prediction_id=prediction_id,
            actual_label=actual_label,
            recorded_at=datetime.now(timezone.utc),
        )
        self.queued += 1
        if self._delay_sec <= 0:
            await self._writer.write(record)
            self.written += 1
            return

        loop = asyncio.get_running_loop()
        await self._queue.put((loop.time() + self._delay_sec, record))

    async def _drain_loop(self) -> None:
        loop = asyncio.get_running_loop()
        while True:
            item = await self._queue.get()
            if item is None:
                self._queue.task_done()
                break
            due_at, record = item
            wait = due_at - loop.time()
            if wait > 0:
                await asyncio.sleep(wait)
            await self._writer.write(record)
            self.written += 1
            self._queue.task_done()

    async def flush_and_close(self) -> None:
        if self._worker is not None:
            await self._queue.put(None)
            await self._worker
            self._worker = None
        await self._writer.close()
