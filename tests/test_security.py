from inferpilot.reliability import CircuitBreaker, CircuitState
from inferpilot.security import ApiKeyStore, RateLimiter


def test_api_keys_are_hashed_revocable_and_role_scoped() -> None:
    store = ApiKeyStore()
    secret, principal = store.create_key("tenant-a", "developer")
    assert secret.startswith("ipk_")
    assert store.verify(secret) == principal
    assert secret not in str(store.audit())
    assert store.revoke(principal.key_id) is True
    assert store.verify(secret) is None


def test_api_keys_persist_across_store_instances(tmp_path: object) -> None:
    path = str(tmp_path / "keys.db")
    first = ApiKeyStore(path)
    secret, principal = first.create_key("tenant-persistent", "developer")
    second = ApiKeyStore(path)
    assert second.verify(secret) == principal
    assert second.revoke(principal.key_id)
    assert ApiKeyStore(path).verify(secret) is None


def test_rate_limiter_is_tenant_specific() -> None:
    limiter = RateLimiter(2)
    assert limiter.allow("a", now=60)
    assert limiter.allow("a", now=60)
    assert not limiter.allow("a", now=60)
    assert limiter.allow("b", now=60)


def test_circuit_breaker_recovers_through_half_open_probe() -> None:
    breaker = CircuitBreaker(failure_threshold=2, recovery_timeout_seconds=10)
    breaker.failure(now=100)
    breaker.failure(now=100)
    assert breaker.state == CircuitState.OPEN
    assert not breaker.allow(now=105)
    assert breaker.allow(now=111)
    assert breaker.state == CircuitState.HALF_OPEN
    breaker.success()
    assert breaker.state == CircuitState.CLOSED
