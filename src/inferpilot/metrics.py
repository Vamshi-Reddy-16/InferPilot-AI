"""Prometheus-compatible metrics with an in-memory fallback."""

from collections import defaultdict
from threading import Lock


class Metrics:
    def __init__(self) -> None:
        self._counters: defaultdict[str, float] = defaultdict(float)
        self._observations: defaultdict[str, list[float]] = defaultdict(list)
        self._lock = Lock()

    def inc(self, name: str, value: float = 1, labels: dict[str, str] | None = None) -> None:
        key = self._key(name, labels)
        with self._lock:
            self._counters[key] += value

    def observe(self, name: str, value: float, labels: dict[str, str] | None = None) -> None:
        key = self._key(name, labels)
        with self._lock:
            self._observations[key].append(value)

    @staticmethod
    def _key(name: str, labels: dict[str, str] | None) -> str:
        if not labels:
            return name
        encoded = ",".join(f'{key}="{value}"' for key, value in sorted(labels.items()))
        return f"{name}{{{encoded}}}"

    def render(self) -> str:
        lines: list[str] = []
        with self._lock:
            for key, value in sorted(self._counters.items()):
                lines.append(f"{key} {value}")
            for key, values in sorted(self._observations.items()):
                if not values:
                    continue
                lines.append(f"{key}_count {len(values)}")
                lines.append(f"{key}_sum {sum(values)}")
        return "\n".join(lines) + "\n"
