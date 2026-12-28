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

    async def record_request(self, values: dict[str, Any]) -> None:
        await asyncio.to_thread(self._record_request, values)

    def _record_request(self, values: dict[str, Any]) -> None:
        with self._connect() as db:
            db.execute(
                "INSERT OR REPLACE INTO requests VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    values["request_id"],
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

    async def get_request(self, request_id: str) -> Optional[dict[str, Any]]:
        return await asyncio.to_thread(self._get_request, request_id)

    def _get_request(self, request_id: str) -> Optional[dict[str, Any]]:
        with self._connect() as db:
            request = db.execute(
                "SELECT * FROM requests WHERE request_id = ?", (request_id,)
            ).fetchone()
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
