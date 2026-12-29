"""Small, dependency-light API security and rate-limiting primitives."""

import hashlib
import hmac
import secrets
import time
from dataclasses import dataclass
from threading import Lock


@dataclass(frozen=True)
class Principal:
    tenant_id: str
    role: str
    key_id: str


@dataclass
class _KeyRecord:
    key_id: str
    tenant_id: str
    role: str
    salt: bytes
    digest: bytes
    revoked: bool = False
    last_used_at: float | None = None


class ApiKeyStore:
    """In-memory API-key store; only salted hashes are retained."""

    def __init__(self) -> None:
        self._records: dict[str, _KeyRecord] = {}
        self._lock = Lock()

    @staticmethod
    def _digest(secret: str, salt: bytes) -> bytes:
        return hashlib.pbkdf2_hmac("sha256", secret.encode(), salt, 120_000)

    def create_key(self, tenant_id: str, role: str) -> tuple[str, Principal]:
        if role not in {"admin", "developer"}:
            raise ValueError("role must be admin or developer")
        if not tenant_id or len(tenant_id) > 128:
            raise ValueError("tenant_id is invalid")
        secret = "ipk_" + secrets.token_urlsafe(32)
        key_id = secrets.token_hex(12)
        salt = secrets.token_bytes(16)
        record = _KeyRecord(key_id, tenant_id, role, salt, self._digest(secret, salt))
        with self._lock:
            self._records[key_id] = record
        return secret, Principal(tenant_id, role, key_id)

    def verify(self, presented: str | None) -> Principal | None:
        if not presented or not presented.startswith("ipk_"):
            return None
        with self._lock:
            for record in self._records.values():
                if record.revoked:
                    continue
                if hmac.compare_digest(self._digest(presented, record.salt), record.digest):
                    record.last_used_at = time.time()
                    return Principal(record.tenant_id, record.role, record.key_id)
        return None

    def revoke(self, key_id: str) -> bool:
        with self._lock:
            record = self._records.get(key_id)
            if record is None:
                return False
            record.revoked = True
            return True

    def audit(self) -> list[dict[str, object]]:
        with self._lock:
            return [
                {
                    "key_id": record.key_id,
                    "tenant_id": record.tenant_id,
                    "role": record.role,
                    "revoked": record.revoked,
                    "last_used_at": record.last_used_at,
                }
                for record in self._records.values()
            ]


class RateLimiter:
    """Fixed-window limiter with tenant-specific counters."""

    def __init__(self, requests_per_minute: int = 60) -> None:
        if requests_per_minute <= 0:
            raise ValueError("requests_per_minute must be positive")
        self.limit = requests_per_minute
        self._windows: dict[str, tuple[int, int]] = {}
        self._lock = Lock()

    def allow(self, tenant_id: str, now: float | None = None) -> bool:
        current = int((now if now is not None else time.time()) // 60)
        with self._lock:
            window, count = self._windows.get(tenant_id, (current, 0))
            if window != current:
                window, count = current, 0
            if count >= self.limit:
                self._windows[tenant_id] = (window, count)
                return False
            self._windows[tenant_id] = (window, count + 1)
            return True


class RedisRateLimiter:
    """Optional shared fixed-window limiter using Redis INCR/EXPIRE."""

    def __init__(
        self, client: object, requests_per_minute: int, prefix: str = "inferpilot:rl:"
    ) -> None:
        self.client = client
        self.limit = requests_per_minute
        self.prefix = prefix

    @classmethod
    def from_url(cls, url: str, requests_per_minute: int) -> "RedisRateLimiter":
        try:
            from redis import Redis  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError("install the cache extra to use Redis rate limiting") from exc
        return cls(Redis.from_url(url), requests_per_minute)

    def allow(self, tenant_id: str, now: float | None = None) -> bool:
        window = int((now if now is not None else time.time()) // 60)
        key = f"{self.prefix}{tenant_id}:{window}"
        count = int(self.client.incr(key))  # type: ignore[attr-defined]
        if count == 1:
            self.client.expire(key, 61)  # type: ignore[attr-defined]
        return count <= self.limit
