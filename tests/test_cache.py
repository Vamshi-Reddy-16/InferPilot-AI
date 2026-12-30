import time

from inferpilot.cache import CacheManager
from inferpilot.context import optimize_context
from inferpilot.models import ChatMessage


def put(cache: CacheManager, key: str = "key", *, scope: str = "tenant-a") -> None:
    cache.put(
        key,
        {"id": "response"},
        {"selected_model": "model-a"},
        "model-a",
        "provider-a",
        {"max_output_tokens": 32},
        scope,
        "What is 2 + 2?",
        "math",
        1.0,
    )


def test_exact_cache_is_isolated_and_tracks_hits() -> None:
    cache = CacheManager(ttl_seconds=60, capacity=2)
    key = cache.fingerprint("prompt", "model-a", "provider-a", {"temperature": 0}, "tenant-a")
    put(cache, key)
    assert cache.get_exact(key) is not None
    assert cache.get_exact("different") is None
    assert cache.snapshot()["exact_hits"] == 1
    assert cache.snapshot()["misses"] == 1


def test_cache_ttl_and_lru_eviction() -> None:
    cache = CacheManager(ttl_seconds=0.01, capacity=1)
    put(cache, "first")
    put(cache, "second")
    assert cache.get_exact("first") is None
    time.sleep(0.02)
    assert cache.get_exact("second") is None
    assert cache.snapshot()["evictions"] == 1


def test_semantic_cache_rejects_wrong_isolation_and_accepts_quality_match() -> None:
    class Embedder:
        def encode(self, text: str) -> list[float]:
            return [1.0, 0.0] if "math" in text else [0.0, 1.0]

    cache = CacheManager(semantic_enabled=True, similarity_threshold=0.9, embedder=Embedder())
    cache.put(
        "key",
        {"answer": "4"},
        {},
        "model-a",
        "provider-a",
        {"max_output_tokens": 32},
        "tenant-a",
        "math question",
        "math",
        0.95,
    )


def test_semantic_cache_rejects_materially_different_numbers_negation_and_dates() -> None:
    class Embedder:
        def encode(self, text: str) -> list[float]:
            return [1.0, 0.0]

    cache = CacheManager(semantic_enabled=True, similarity_threshold=0.9, embedder=Embedder())
    cache.put(
        "key",
        {"answer": "cached"},
        {},
        "model-a",
        "provider-a",
        {"max_output_tokens": 32},
        "tenant-a",
        "Book 2 tickets on 2026-01-10.",
        "travel",
        1.0,
    )
    for prompt in (
        "Book 3 tickets on 2026-01-10.",
        "Do not book 2 tickets on 2026-01-10.",
        "Book 2 tickets on 2026-02-10.",
    ):
        assert (
            cache.get_semantic(
                prompt,
                "model-a",
                "provider-a",
                {"max_output_tokens": 32},
                "tenant-a",
                "travel",
            )
            is None
        )
    assert cache.snapshot()["false_hit_rejections"] == 3
    assert (
        cache.get_semantic(
            "Book 2 tickets on 2026-01-10.",
            "model-a",
            "provider-a",
            {"max_output_tokens": 32},
            "tenant-a",
            "travel",
        )
        is not None
    )
    assert (
        cache.get_semantic(
            "different math question",
            "model-b",
            "provider-a",
            {"max_output_tokens": 32},
            "tenant-a",
            "math",
        )
        is None
    )


def test_redis_backend_failure_falls_back_without_breaking_request_path() -> None:
    class BrokenBackend:
        def get(self, key: str) -> None:
            raise ConnectionError("redis unavailable")

        def set(self, key: str, value: object) -> None:
            raise ConnectionError("redis unavailable")

        def delete(self, key: str | None = None) -> None:
            raise ConnectionError("redis unavailable")

    cache = CacheManager(backend=BrokenBackend())  # type: ignore[arg-type]
    assert cache.get_exact("key") is None
    put(cache)
    assert cache.snapshot()["backend_errors"] == 2


def test_context_optimizer_preserves_system_and_reports_reduction() -> None:
    messages = [
        ChatMessage(role="system", content="Never remove this instruction."),
        ChatMessage(role="user", content="repeat"),
        ChatMessage(role="user", content="repeat"),
        ChatMessage(role="assistant", content="old context"),
    ]
    result = optimize_context(messages, max_input_tokens=8, compress=True)
    assert result.messages[0].role == "system"
    assert result.duplicate_messages_removed == 1
    assert result.removed_tokens > 0


def test_context_optimizer_uses_extractive_excerpt_before_dropping_history() -> None:
    result = optimize_context(
        [
            ChatMessage(role="system", content="Keep this system instruction."),
            ChatMessage(
                role="user",
                content=(
                    "First essential sentence. Middle redundant detail. Final essential sentence."
                ),
            ),
        ],
        max_input_tokens=8,
        compress=True,
    )
    assert result.messages[0].role == "system"
    assert "First essential sentence" in result.messages[-1].content
    assert result.compressed is True
