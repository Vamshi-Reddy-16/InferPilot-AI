"""Sanitized local SQLite telemetry store."""

import asyncio
import sqlite3
from datetime import datetime, timezone
from typing import Any, Optional


class TelemetryStore:
    def __init__(self, path: str) -> None:
        self.path = path
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path)
        connection.row_factory = sqlite3.Row
        return connection

    def _initialize(self) -> None:
        with self._connect() as db:
            db.executescript("""
            CREATE TABLE IF NOT EXISTS requests (
                request_id TEXT PRIMARY KEY,
                tenant_id TEXT NOT NULL DEFAULT 'public',
                created_at TEXT NOT NULL,
                selected_model TEXT,
                selected_provider TEXT,
                success INTEGER NOT NULL,
                total_latency_ms REAL,
                estimated_cost_usd REAL,
                error_classification TEXT
            );
            CREATE TABLE IF NOT EXISTS attempts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                request_id TEXT NOT NULL,
                provider TEXT NOT NULL,
                model TEXT NOT NULL,
                attempt_number INTEGER NOT NULL,
                success INTEGER NOT NULL,
                input_tokens INTEGER,
                output_tokens INTEGER,
                estimated_input_tokens INTEGER,
                estimated_output_tokens INTEGER,
                time_to_first_token_ms REAL,
                total_latency_ms REAL,
                estimated_cost_usd REAL,
                error_classification TEXT,
                fallback_reason TEXT,
                FOREIGN KEY(request_id) REFERENCES requests(request_id)
            );
            """)
            columns = {row[1] for row in db.execute("PRAGMA table_info(requests)")}
            if "tenant_id" not in columns:
                db.execute(
                    "ALTER TABLE requests ADD COLUMN tenant_id TEXT NOT NULL DEFAULT 'public'"
                )

    async def record_request(self, values: dict[str, Any]) -> None:
        await asyncio.to_thread(self._record_request, values)

    def _record_request(self, values: dict[str, Any]) -> None:
        with self._connect() as db:
            db.execute(
                "INSERT OR REPLACE INTO requests "
                "(request_id, tenant_id, created_at, selected_model, selected_provider, "
                "success, total_latency_ms, estimated_cost_usd, error_classification) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    values["request_id"],
                    values.get("tenant_id", "public"),
                    datetime.now(timezone.utc).isoformat(),
                    values.get("selected_model"),
                    values.get("selected_provider"),
                    int(values.get("success", False)),
                    values.get("total_latency_ms"),
                    values.get("estimated_cost_usd"),
                    values.get("error_classification"),
                ),
            )

    async def record_attempt(self, values: dict[str, Any]) -> None:
        await asyncio.to_thread(self._record_attempt, values)

    def _record_attempt(self, values: dict[str, Any]) -> None:
        with self._connect() as db:
            db.execute(
                "INSERT INTO attempts (request_id, provider, model, attempt_number, "
                "success, input_tokens, output_tokens, estimated_input_tokens, "
                "estimated_output_tokens, time_to_first_token_ms, total_latency_ms, "
                "estimated_cost_usd, error_classification, fallback_reason) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                tuple(
                    values.get(key)
                    for key in (
                        "request_id",
                        "provider",
                        "model",
                        "attempt_number",
                        "success",
                        "input_tokens",
                        "output_tokens",
                        "estimated_input_tokens",
                        "estimated_output_tokens",
                        "time_to_first_token_ms",
                        "total_latency_ms",
                        "estimated_cost_usd",
                        "error_classification",
                        "fallback_reason",
                    )
                ),
            )

    async def get_request(
        self, request_id: str, tenant_id: str | None = None
    ) -> Optional[dict[str, Any]]:
        return await asyncio.to_thread(self._get_request, request_id, tenant_id)

    def _get_request(self, request_id: str, tenant_id: str | None) -> Optional[dict[str, Any]]:
        with self._connect() as db:
            query = "SELECT * FROM requests WHERE request_id = ?"
            params: tuple[str, ...] = (request_id,)
            if tenant_id is not None:
                query += " AND tenant_id = ?"
                params += (tenant_id,)
            request = db.execute(query, params).fetchone()
            if not request:
                return None
            attempts = db.execute(
                "SELECT * FROM attempts WHERE request_id = ? ORDER BY id", (request_id,)
            ).fetchall()
            return {
                "request": dict(request),
                "attempts": [dict(attempt) for attempt in attempts],
                "sanitized": True,
            }

    async def summary(self) -> dict[str, Any]:
        return await asyncio.to_thread(self._summary)

    async def recent_requests(
        self, limit: int = 50, offset: int = 0, tenant_id: str | None = None
    ) -> list[dict[str, Any]]:
        return await asyncio.to_thread(self._recent_requests, limit, offset, tenant_id)

    def _recent_requests(
        self, limit: int, offset: int, tenant_id: str | None
    ) -> list[dict[str, Any]]:
        bounded_limit = min(max(limit, 1), 200)
        bounded_offset = max(offset, 0)
        with self._connect() as db:
            query = "SELECT * FROM requests"
            params: tuple[object, ...] = ()
            if tenant_id is not None:
                query += " WHERE tenant_id = ?"
                params = (tenant_id,)
            query += " ORDER BY created_at DESC LIMIT ? OFFSET ?"
            params += (bounded_limit, bounded_offset)
            return [dict(row) for row in db.execute(query, params).fetchall()]

    def _summary(self) -> dict[str, Any]:
        with self._connect() as db:
            row = db.execute(
                "SELECT COUNT(*) AS total, SUM(success) AS successes, "
                "AVG(total_latency_ms) AS avg_latency_ms, "
                "SUM(estimated_cost_usd) AS total_estimated_cost_usd FROM requests"
            ).fetchone()
            attempts = db.execute("SELECT COUNT(*) AS total_attempts FROM attempts").fetchone()
            total = int(row["total"] or 0)
            successes = int(row["successes"] or 0)
            return {
                "requests": total,
                "successes": successes,
                "failures": total - successes,
                "success_rate": successes / total if total else None,
                "average_latency_ms": row["avg_latency_ms"],
                "total_estimated_cost_usd": row["total_estimated_cost_usd"],
                "attempts": int(attempts["total_attempts"] or 0),
            }


class PostgresTelemetryStore:
    """Optional PostgreSQL telemetry store with the same sanitized contract."""

    def __init__(self, dsn: str) -> None:
        try:
            from psycopg_pool import ConnectionPool  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError("install the postgres extra to use PostgreSQL telemetry") from exc
        self._pool = ConnectionPool(dsn, min_size=1, max_size=10, open=True)
        self._initialize()

    def _initialize(self) -> None:
        with self._pool.connection() as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    """
                    CREATE TABLE IF NOT EXISTS requests (
                        request_id TEXT PRIMARY KEY,
                        tenant_id TEXT NOT NULL DEFAULT 'public',
                        created_at TIMESTAMPTZ NOT NULL,
                        selected_model TEXT, selected_provider TEXT,
                        success BOOLEAN NOT NULL, total_latency_ms DOUBLE PRECISION,
                        estimated_cost_usd DOUBLE PRECISION, error_classification TEXT
                    );
                    CREATE TABLE IF NOT EXISTS attempts (
                        id BIGSERIAL PRIMARY KEY,
                        request_id TEXT NOT NULL REFERENCES requests(request_id),
                        provider TEXT NOT NULL, model TEXT NOT NULL,
                        attempt_number INTEGER NOT NULL,
                        success BOOLEAN NOT NULL, input_tokens INTEGER, output_tokens INTEGER,
                        estimated_input_tokens INTEGER, estimated_output_tokens INTEGER,
                        time_to_first_token_ms DOUBLE PRECISION, total_latency_ms DOUBLE PRECISION,
                        estimated_cost_usd DOUBLE PRECISION,
                        error_classification TEXT, fallback_reason TEXT
                    );
                    """
                )

    async def record_request(self, values: dict[str, Any]) -> None:
        await asyncio.to_thread(self._record_request, values)

    def _record_request(self, values: dict[str, Any]) -> None:
        with self._pool.connection() as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    "INSERT INTO requests (request_id, tenant_id, created_at, selected_model, "
                    "selected_provider, success, total_latency_ms, estimated_cost_usd, "
                    "error_classification) "
                    "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s) "
                    "ON CONFLICT (request_id) DO UPDATE SET success = EXCLUDED.success, "
                    "total_latency_ms = EXCLUDED.total_latency_ms, "
                    "error_classification = EXCLUDED.error_classification",
                    (
                        values["request_id"],
                        values.get("tenant_id", "public"),
                        datetime.now(timezone.utc),
                        values.get("selected_model"),
                        values.get("selected_provider"),
                        bool(values.get("success", False)),
                        values.get("total_latency_ms"),
                        values.get("estimated_cost_usd"),
                        values.get("error_classification"),
                    ),
                )

    async def record_attempt(self, values: dict[str, Any]) -> None:
        await asyncio.to_thread(self._record_attempt, values)

    def _record_attempt(self, values: dict[str, Any]) -> None:
        with self._pool.connection() as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    "INSERT INTO attempts (request_id, provider, model, attempt_number, success, "
                    "input_tokens, output_tokens, estimated_input_tokens, estimated_output_tokens, "
                    "time_to_first_token_ms, total_latency_ms, estimated_cost_usd, "
                    "error_classification, fallback_reason) "
                    "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
                    tuple(
                        values.get(key)
                        for key in (
                            "request_id",
                            "provider",
                            "model",
                            "attempt_number",
                            "success",
                            "input_tokens",
                            "output_tokens",
                            "estimated_input_tokens",
                            "estimated_output_tokens",
                            "time_to_first_token_ms",
                            "total_latency_ms",
                            "estimated_cost_usd",
                            "error_classification",
                            "fallback_reason",
                        )
                    ),
                )

    async def get_request(
        self, request_id: str, tenant_id: str | None = None
    ) -> Optional[dict[str, Any]]:
        return await asyncio.to_thread(self._get_request, request_id, tenant_id)

    def _get_request(self, request_id: str, tenant_id: str | None) -> Optional[dict[str, Any]]:
        with self._pool.connection() as connection:
            with connection.cursor() as cursor:
                if tenant_id is None:
                    cursor.execute("SELECT * FROM requests WHERE request_id = %s", (request_id,))
                else:
                    cursor.execute(
                        "SELECT * FROM requests WHERE request_id = %s AND tenant_id = %s",
                        (request_id, tenant_id),
                    )
                request = cursor.fetchone()
                if request is None:
                    return None
                columns = [item.name for item in cursor.description]
                request_value = dict(zip(columns, request, strict=True))
                cursor.execute(
                    "SELECT * FROM attempts WHERE request_id = %s ORDER BY id", (request_id,)
                )
                attempt_columns = [item.name for item in cursor.description]
                return {
                    "request": request_value,
                    "attempts": [
                        dict(zip(attempt_columns, row, strict=True)) for row in cursor.fetchall()
                    ],
                    "sanitized": True,
                }

    async def recent_requests(
        self, limit: int = 50, offset: int = 0, tenant_id: str | None = None
    ) -> list[dict[str, Any]]:
        return await asyncio.to_thread(self._recent_requests, limit, offset, tenant_id)

    def _recent_requests(
        self, limit: int, offset: int, tenant_id: str | None
    ) -> list[dict[str, Any]]:
        bounded_limit = min(max(limit, 1), 200)
        bounded_offset = max(offset, 0)
        with self._pool.connection() as connection:
            with connection.cursor() as cursor:
                if tenant_id is None:
                    cursor.execute(
                        "SELECT * FROM requests ORDER BY created_at DESC LIMIT %s OFFSET %s",
                        (bounded_limit, bounded_offset),
                    )
                else:
                    cursor.execute(
                        "SELECT * FROM requests WHERE tenant_id = %s "
                        "ORDER BY created_at DESC LIMIT %s OFFSET %s",
                        (tenant_id, bounded_limit, bounded_offset),
                    )
                columns = [item.name for item in cursor.description]
                return [dict(zip(columns, row, strict=True)) for row in cursor.fetchall()]

    async def summary(self) -> dict[str, Any]:
        return await asyncio.to_thread(self._summary)

    def _summary(self) -> dict[str, Any]:
        with self._pool.connection() as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    "SELECT COUNT(*) AS total, SUM(success::int) AS successes, "
                    "AVG(total_latency_ms) AS avg_latency_ms, "
                    "SUM(estimated_cost_usd) AS total_cost FROM requests"
                )
                total, successes, latency, cost = cursor.fetchone()
                cursor.execute("SELECT COUNT(*) FROM attempts")
                attempts = cursor.fetchone()[0]
                total = int(total or 0)
                successes = int(successes or 0)
                return {
                    "requests": total,
                    "successes": successes,
                    "failures": total - successes,
                    "success_rate": successes / total if total else None,
                    "average_latency_ms": latency,
                    "total_estimated_cost_usd": cost,
                    "attempts": int(attempts),
                }
