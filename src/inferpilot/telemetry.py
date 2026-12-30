"""Sanitized local SQLite telemetry store."""

import asyncio
import sqlite3
from datetime import datetime, timezone
from statistics import median
from typing import Any, Optional


def _percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int((len(ordered) - 1) * fraction)))
    return ordered[index]


def _latency_summary(rows: list[dict[str, Any]]) -> dict[str, float | None]:
    latencies = [
        float(row["total_latency_ms"]) for row in rows if row.get("total_latency_ms") is not None
    ]
    return {
        "average_latency_ms": sum(latencies) / len(latencies) if latencies else None,
        "median_latency_ms": median(latencies) if latencies else None,
        "p50_latency_ms": _percentile(latencies, 0.50),
        "p95_latency_ms": _percentile(latencies, 0.95),
        "p99_latency_ms": _percentile(latencies, 0.99),
    }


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
                input_tokens INTEGER,
                output_tokens INTEGER,
                total_tokens INTEGER,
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
            for column in ("input_tokens", "output_tokens", "total_tokens"):
                if column not in columns:
                    db.execute(f"ALTER TABLE requests ADD COLUMN {column} INTEGER")

    async def record_request(self, values: dict[str, Any]) -> None:
        await asyncio.to_thread(self._record_request, values)

    def _record_request(self, values: dict[str, Any]) -> None:
        with self._connect() as db:
            db.execute(
                "INSERT OR REPLACE INTO requests "
                "(request_id, tenant_id, created_at, selected_model, selected_provider, "
                "success, total_latency_ms, estimated_cost_usd, input_tokens, output_tokens, "
                "total_tokens, error_classification) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    values["request_id"],
                    values.get("tenant_id", "public"),
                    datetime.now(timezone.utc).isoformat(),
                    values.get("selected_model"),
                    values.get("selected_provider"),
                    int(values.get("success", False)),
                    values.get("total_latency_ms"),
                    values.get("estimated_cost_usd"),
                    values.get("input_tokens"),
                    values.get("output_tokens"),
                    values.get("total_tokens"),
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

    async def summary(self, tenant_id: str | None = None) -> dict[str, Any]:
        return await asyncio.to_thread(self._summary, tenant_id)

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

    def _summary(self, tenant_id: str | None = None) -> dict[str, Any]:
        with self._connect() as db:
            rows = [dict(row) for row in db.execute("SELECT * FROM requests").fetchall()]
            if tenant_id is not None:
                rows = [row for row in rows if row["tenant_id"] == tenant_id]
            attempt_query = "SELECT COUNT(*) AS total_attempts FROM attempts"
            attempt_params: tuple[object, ...] = ()
            if tenant_id is not None:
                attempt_query += (
                    " WHERE request_id IN (SELECT request_id FROM requests WHERE tenant_id = ?)"
                )
                attempt_params = (tenant_id,)
            attempts = db.execute(attempt_query, attempt_params).fetchone()
            total = len(rows)
            successes = sum(int(row["success"] or 0) for row in rows)
            return {
                "requests": total,
                "successes": successes,
                "failures": total - successes,
                "success_rate": successes / total if total else None,
                **_latency_summary(rows),
                "total_estimated_cost_usd": sum(
                    float(row["estimated_cost_usd"] or 0) for row in rows
                ),
                "successful_total_tokens": sum(
                    int(row["total_tokens"] or 0) for row in rows if row["success"]
                ),
                "attempts": int(attempts["total_attempts"] or 0),
                "empty": total == 0,
            }

    async def timeseries(
        self, hours: int = 24, bucket_minutes: int = 60, tenant_id: str | None = None
    ) -> list[dict[str, Any]]:
        return await asyncio.to_thread(self._timeseries, hours, bucket_minutes, tenant_id)

    def _timeseries(
        self, hours: int, bucket_minutes: int, tenant_id: str | None
    ) -> list[dict[str, Any]]:
        bounded_hours = min(max(hours, 1), 168)
        bounded_bucket = min(max(bucket_minutes, 1), 1440)
        with self._connect() as db:
            query = "SELECT * FROM requests WHERE created_at >= datetime('now', ?)"
            params: list[object] = [f"-{bounded_hours} hours"]
            if tenant_id is not None:
                query += " AND tenant_id = ?"
                params.append(tenant_id)
            rows = [dict(row) for row in db.execute(query, params).fetchall()]
        buckets: dict[str, list[dict[str, Any]]] = {}
        for row in rows:
            created = str(row["created_at"])
            try:
                moment = datetime.fromisoformat(created.replace("Z", "+00:00"))
                epoch = int(moment.timestamp())
                bucket_epoch = epoch - (epoch % (bounded_bucket * 60))
                key = datetime.fromtimestamp(bucket_epoch, timezone.utc).isoformat()
            except ValueError:
                key = created
            buckets.setdefault(key, []).append(row)
        return [
            {
                "timestamp": key,
                "requests": len(items),
                "successes": sum(int(item["success"] or 0) for item in items),
                **_latency_summary(items),
                "tokens": sum(int(item["total_tokens"] or 0) for item in items),
                "estimated_cost_usd": sum(float(item["estimated_cost_usd"] or 0) for item in items),
            }
            for key, items in sorted(buckets.items())
        ]


class PostgresTelemetryStore:
    """Optional PostgreSQL telemetry store with the same sanitized contract."""

    def __init__(self, dsn: str) -> None:
        try:
            from psycopg_pool import ConnectionPool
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
                        estimated_cost_usd DOUBLE PRECISION, input_tokens INTEGER,
                        output_tokens INTEGER, total_tokens INTEGER, error_classification TEXT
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
                    ALTER TABLE requests ADD COLUMN IF NOT EXISTS input_tokens INTEGER;
                    ALTER TABLE requests ADD COLUMN IF NOT EXISTS output_tokens INTEGER;
                    ALTER TABLE requests ADD COLUMN IF NOT EXISTS total_tokens INTEGER;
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
                    "input_tokens, output_tokens, total_tokens, error_classification) "
                    "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s) "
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
                        values.get("input_tokens"),
                        values.get("output_tokens"),
                        values.get("total_tokens"),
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
                assert cursor.description is not None
                columns = [item.name for item in cursor.description]
                request_value = dict(zip(columns, request, strict=True))
                cursor.execute(
                    "SELECT * FROM attempts WHERE request_id = %s ORDER BY id", (request_id,)
                )
                assert cursor.description is not None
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
                assert cursor.description is not None
                columns = [item.name for item in cursor.description]
                return [dict(zip(columns, row, strict=True)) for row in cursor.fetchall()]

    async def summary(self, tenant_id: str | None = None) -> dict[str, Any]:
        return await asyncio.to_thread(self._summary, tenant_id)

    def _summary(self, tenant_id: str | None = None) -> dict[str, Any]:
        with self._pool.connection() as connection:
            with connection.cursor() as cursor:
                if tenant_id is None:
                    cursor.execute("SELECT * FROM requests")
                else:
                    cursor.execute("SELECT * FROM requests WHERE tenant_id = %s", (tenant_id,))
                assert cursor.description is not None
                columns = [item.name for item in cursor.description]
                rows = [dict(zip(columns, row, strict=True)) for row in cursor.fetchall()]
                cursor.execute("SELECT COUNT(*) FROM attempts")
                attempt_row = cursor.fetchone()
                assert attempt_row is not None
                attempts = attempt_row[0]
                total = len(rows)
                successes = sum(int(row["success"]) for row in rows)
                return {
                    "requests": total,
                    "successes": successes,
                    "failures": total - successes,
                    "success_rate": successes / total if total else None,
                    **_latency_summary(rows),
                    "total_estimated_cost_usd": sum(
                        float(row["estimated_cost_usd"] or 0) for row in rows
                    ),
                    "successful_total_tokens": sum(
                        int(row["total_tokens"] or 0) for row in rows if row["success"]
                    ),
                    "attempts": int(attempts),
                }

    async def timeseries(
        self, hours: int = 24, bucket_minutes: int = 60, tenant_id: str | None = None
    ) -> list[dict[str, Any]]:
        bounded_hours = min(max(hours, 1), 168)
        bounded_bucket = min(max(bucket_minutes, 1), 1440)
        with self._pool.connection() as connection:
            with connection.cursor() as cursor:
                query = (
                    "SELECT * FROM requests WHERE created_at >= NOW() - (%s * INTERVAL '1 hour')"
                )
                params: tuple[object, ...] = (bounded_hours,)
                if tenant_id is not None:
                    query += " AND tenant_id = %s"
                    params += (tenant_id,)
                cursor.execute(query, params)
                assert cursor.description is not None
                columns = [item.name for item in cursor.description]
                rows = [dict(zip(columns, row, strict=True)) for row in cursor.fetchall()]
        buckets: dict[str, list[dict[str, Any]]] = {}
        for row in rows:
            moment = row["created_at"].astimezone(timezone.utc)
            epoch = int(moment.timestamp())
            bucket_epoch = epoch - (epoch % (bounded_bucket * 60))
            key = datetime.fromtimestamp(bucket_epoch, timezone.utc).isoformat()
            buckets.setdefault(key, []).append(row)
        return [
            {
                "timestamp": key,
                "requests": len(items),
                "successes": sum(int(item["success"] or 0) for item in items),
                **_latency_summary(items),
                "tokens": sum(int(item["total_tokens"] or 0) for item in items),
                "estimated_cost_usd": sum(float(item["estimated_cost_usd"] or 0) for item in items),
            }
            for key, items in sorted(buckets.items())
        ]
