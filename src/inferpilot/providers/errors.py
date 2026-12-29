"""Provider-neutral error taxonomy."""

from typing import Optional


class ProviderError(Exception):
    def __init__(
        self,
        message: str,
        classification: str,
        transient: bool = False,
        status_code: Optional[int] = None,
    ) -> None:
        super().__init__(message)
        self.classification = classification
        self.transient = transient
        self.status_code = status_code


def normalize_error(exc: Exception) -> ProviderError:
    response = getattr(exc, "response", None)
    raw_status = (
        getattr(exc, "status_code", None)
        or getattr(exc, "code", None)
        or getattr(exc, "status", None)
        or getattr(response, "status_code", None)
    )
    try:
        status = int(raw_status) if raw_status is not None else None
    except (TypeError, ValueError):
        status = None
    if status == 401 or status == 403:
        return ProviderError("provider authentication failed", "authentication", False, status)
    if status == 429:
        return ProviderError("provider rate limit exceeded", "rate_limit", True, status)
    if status is not None and int(status) >= 500:
        return ProviderError("provider server error", "server", True, int(status))
    if isinstance(exc, (TimeoutError,)) or "timeout" in type(exc).__name__.lower():
        return ProviderError("provider request timed out", "timeout", True)
    if str(raw_status).upper() in {"UNAVAILABLE", "INTERNAL", "ABORTED"}:
        return ProviderError("provider server error", "server", True, status)
    return ProviderError("provider request failed", "provider", False, status)
