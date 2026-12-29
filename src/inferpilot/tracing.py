"""Optional OpenTelemetry integration that never records prompt content."""

from collections.abc import Iterator
from contextlib import contextmanager

try:
    from opentelemetry import trace
except ImportError:  # pragma: no cover - exercised when the optional extra is absent
    trace = None  # type: ignore[assignment]


@contextmanager
def request_span(name: str) -> Iterator[object]:
    if trace is None:
        yield None
        return
    tracer = trace.get_tracer("inferpilot.api")
    with tracer.start_as_current_span(name) as span:
        span.set_attribute("inferpilot.telemetry.sanitized", True)
        yield span
