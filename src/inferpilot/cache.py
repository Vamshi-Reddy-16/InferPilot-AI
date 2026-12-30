"""Exact and opt-in semantic response caching with strict isolation."""

import hashlib
import json
import math
import re
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Protocol, cast


@dataclass(frozen=True)
class CacheRecord:
    response: dict[str, Any]
    route: dict[str, Any]
    model: str
    provider: str
    generation: dict[str, Any]
    scope: str
    prompt: str
    task_category: str | None
    quality_score: float | None
    created_at: float
    expires_at: float
    embedding: tuple[float, ...] | None = None


@dataclass
class CacheStats:
    exact_hits: int = 0
    semantic_hits: int = 0
    misses: int = 0
    false_hit_rejections: int = 0
    sets: int = 0
    evictions: int = 0
    invalidations: int = 0
    backend_errors: int = 0

    def as_dict(self, entries: int) -> dict[str, int | float]:
        lookups = self.exact_hits + self.semantic_hits + self.misses
        return {
            "exact_hits": self.exact_hits,
            "semantic_hits": self.semantic_hits,
            "misses": self.misses,
            "false_hit_rejections": self.false_hit_rejections,
            "sets": self.sets,
            "evictions": self.evictions,
            "invalidations": self.invalidations,
            "backend_errors": self.backend_errors,
            "entries": entries,
            "hit_rate": (self.exact_hits + self.semantic_hits) / lookups if lookups else 0.0,
        }


class EmbeddingProvider(Protocol):
    def encode(self, text: str) -> list[float]: ...


class RedisClient(Protocol):
    def get(self, key: str) -> str | None: ...
    def set(self, key: str, value: str, ex: int) -> object: ...
    def scan_iter(self, match: str) -> list[str]: ...
    def delete(self, *keys: str) -> object: ...


class SentenceTransformerEmbedder:
    """Lazy optional sentence-transformer adapter; importing it is never mandatory."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "install the semantic extra to use sentence-transformer caching"
            ) from exc
        self._model = SentenceTransformer(model_name)

    def encode(self, text: str) -> list[float]:
        return [float(value) for value in self._model.encode(text, normalize_embeddings=True)]


class CacheBackend(Protocol):
    def get(self, key: str) -> CacheRecord | None: ...
    def set(self, key: str, value: CacheRecord) -> None: ...
    def delete(self, key: str | None = None) -> None: ...


class RedisCacheBackend:
    """Optional Redis backend using JSON values and the same cache contract."""

    def __init__(self, client: RedisClient, prefix: str = "inferpilot:cache:") -> None:
        self.client = client
        self.prefix = prefix

    @classmethod
    def from_url(cls, url: str, prefix: str = "inferpilot:cache:") -> "RedisCacheBackend":
        try:
            from redis import Redis
        except ImportError as exc:
            raise RuntimeError("install the redis extra to use Redis caching") from exc
        return cls(cast(RedisClient, Redis.from_url(url, decode_responses=True)), prefix)

    def get(self, key: str) -> CacheRecord | None:
        raw = self.client.get(self.prefix + key)
        if raw is None:
            return None
        value = json.loads(raw)
        return CacheRecord(
            **value,
            embedding=tuple(value["embedding"]) if value.get("embedding") else None,
        )

    def set(self, key: str, value: CacheRecord) -> None:
        payload = value.__dict__.copy()
        if value.embedding is not None:
            payload["embedding"] = list(value.embedding)
        self.client.set(
            self.prefix + key,
            json.dumps(payload, ensure_ascii=False),
            ex=max(1, int(value.expires_at - time.time())),
        )

    def delete(self, key: str | None = None) -> None:
        if key is None:
            keys = list(self.client.scan_iter(self.prefix + "*"))
            if keys:
                self.client.delete(*keys)
        else:
            self.client.delete(self.prefix + key)


def cosine_similarity(left: tuple[float, ...], right: tuple[float, ...]) -> float:
    if len(left) != len(right) or not left or not right:
        return 0.0
    product = sum(a * b for a, b in zip(left, right, strict=True))
    magnitude = math.sqrt(sum(a * a for a in left) * sum(b * b for b in right))
    return product / magnitude if magnitude else 0.0


def materially_different_prompt(left: str, right: str) -> bool:
    """Reject high-risk semantic reuse before vector similarity is considered."""
    number_pattern = r"\b\d+(?:\.\d+)?\b"
    if re.findall(number_pattern, left) != re.findall(number_pattern, right):
        return True
    date_pattern = r"\b(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
    date_pattern += r"jul(?:y)?|aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|nov(?:ember)?|"
    date_pattern += r"dec(?:ember)?)\b|\b\d{4}-\d{2}-\d{2}\b"
    if re.findall(date_pattern, left.lower()) != re.findall(date_pattern, right.lower()):
        return True
    polarity = ("not", "never", "without", "don't", "do not", "no ")
    if any(token in left.lower() for token in polarity) != any(
        token in right.lower() for token in polarity
    ):
        return True
    opposing = (("increase", "decrease"), ("include", "exclude"), ("before", "after"))
    return any((a in left.lower()) != (a in right.lower()) for pair in opposing for a in pair)


class CacheManager:
    """Capacity-bounded TTL cache with exact keys and opt-in semantic lookup."""

    def __init__(
        self,
        ttl_seconds: float = 300,
        capacity: int = 1000,
        semantic_enabled: bool = False,
        similarity_threshold: float = 0.92,
        semantic_quality_floor: float = 0.8,
        embedder: EmbeddingProvider | None = None,
        backend: CacheBackend | None = None,
    ) -> None:
        if ttl_seconds <= 0 or capacity <= 0:
            raise ValueError("cache TTL and capacity must be positive")
        if not 0 <= similarity_threshold <= 1 or not 0 <= semantic_quality_floor <= 1:
            raise ValueError("cache similarity and quality thresholds must be between 0 and 1")
        self.ttl_seconds = ttl_seconds
        self.capacity = capacity
        self.semantic_enabled = semantic_enabled
        self.similarity_threshold = similarity_threshold
        self.semantic_quality_floor = semantic_quality_floor
        self.embedder = embedder
        self.backend = backend
        self._entries: OrderedDict[str, CacheRecord] = OrderedDict()
        self.stats = CacheStats()

    @staticmethod
    def fingerprint(
        prompt: str,
        model: str,
        provider: str,
        generation: dict[str, Any],
        scope: str,
    ) -> str:
        canonical = json.dumps(
            {
                "prompt": prompt,
                "model": model,
                "provider": provider,
                "generation": generation,
                "scope": scope,
            },
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def _expired(self, record: CacheRecord) -> bool:
        return record.expires_at <= time.time()

    def get_exact(self, key: str) -> CacheRecord | None:
        try:
            record = self.backend.get(key) if self.backend else self._entries.get(key)
        except Exception:
            self.stats.backend_errors += 1
            self.stats.misses += 1
            return None
        if record is None:
            self.stats.misses += 1
            return None
        if self._expired(record):
            self.invalidate(key)
            self.stats.misses += 1
            return None
        if not self.backend:
            self._entries.move_to_end(key)
        self.stats.exact_hits += 1
        return record

    def put(
        self,
        key: str,
        response: dict[str, Any],
        route: dict[str, Any],
        model: str,
        provider: str,
        generation: dict[str, Any],
        scope: str,
        prompt: str,
        task_category: str | None = None,
        quality_score: float | None = None,
    ) -> None:
        now = time.time()
        embedding = None
        if self.semantic_enabled and self.embedder is not None:
            embedding = tuple(self.embedder.encode(prompt))
        record = CacheRecord(
            response=response,
            route=route,
            model=model,
            provider=provider,
            generation=generation,
            scope=scope,
            prompt=prompt,
            task_category=task_category,
            quality_score=quality_score,
            created_at=now,
            expires_at=now + self.ttl_seconds,
            embedding=embedding,
        )
        if self.backend:
            try:
                self.backend.set(key, record)
            except Exception:
                self.stats.backend_errors += 1
                return
        else:
            self._entries[key] = record
            self._entries.move_to_end(key)
            while len(self._entries) > self.capacity:
                self._entries.popitem(last=False)
                self.stats.evictions += 1
        self.stats.sets += 1

    def get_semantic(
        self,
        prompt: str,
        model: str,
        provider: str,
        generation: dict[str, Any],
        scope: str,
        task_category: str | None,
    ) -> CacheRecord | None:
        if not self.semantic_enabled or self.embedder is None:
            return None
        query = tuple(self.embedder.encode(prompt))
        entries = list(self._entries.items())
        best: tuple[float, str, CacheRecord] | None = None
        for key, record in entries:
            if self._expired(record):
                self.invalidate(key)
                continue
            isolated = (
                record.model == model
                and record.provider == provider
                and record.generation == generation
                and record.scope == scope
                and record.task_category == task_category
                and record.quality_score is not None
                and record.quality_score >= self.semantic_quality_floor
                and record.embedding is not None
            )
            if not isolated:
                self.stats.false_hit_rejections += 1
                continue
            if materially_different_prompt(prompt, record.prompt):
                self.stats.false_hit_rejections += 1
                continue
            similarity = cosine_similarity(query, record.embedding or ())
            if similarity >= self.similarity_threshold and (best is None or similarity > best[0]):
                best = (similarity, key, record)
        if best is None:
            self.stats.misses += 1
            return None
        self.stats.semantic_hits += 1
        return best[2]

    def invalidate(self, key: str | None = None) -> None:
        if self.backend:
            try:
                self.backend.delete(key)
            except Exception:
                self.stats.backend_errors += 1
        elif key is None:
            self._entries.clear()
        else:
            self._entries.pop(key, None)
        self.stats.invalidations += 1

    def snapshot(self) -> dict[str, int | float]:
        return self.stats.as_dict(len(self._entries))
