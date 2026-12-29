"""Optional learned routing estimates with a safe deterministic fallback."""

from pathlib import Path
from typing import Any

from inferpilot.ml import lexical_features
from inferpilot.models import ModelCapability, RouteRequest


class LearnedEstimator:
    def __init__(self, bundle: dict[str, Any]) -> None:
        self._bundle = bundle

    @classmethod
    def load(cls, path: str) -> "LearnedEstimator | None":
        try:
            from joblib import load

            artifact = Path(path)
            if not artifact.is_file():
                return None
            bundle = load(artifact)
            if not isinstance(bundle, dict):
                return None
            required = {"tfidf", "categories", "numerics", "quality_ridge", "latency_ridge"}
            return cls(bundle) if required.issubset(bundle) else None
        except (ImportError, OSError, ValueError):
            return None

    def predict(
        self, request: RouteRequest, capability: ModelCapability
    ) -> tuple[float, float] | None:
        try:
            from scipy.sparse import hstack

            prompt = "\n".join(message.content for message in request.messages)
            tfidf = self._bundle["tfidf"].transform([prompt])
            categories = self._bundle["categories"].transform(
                [{"task_category": "unknown", "model": capability.model_id}]
            )
            numerics = self._bundle["numerics"].transform([lexical_features(prompt)])
            matrix = hstack([tfidf, categories, numerics]).tocsr()
            quality = float(self._bundle["quality_ridge"].predict(matrix)[0])
            latency = max(0.0, float(self._bundle["latency_ridge"].predict(matrix)[0]))
            if not 0 <= quality <= 1:
                return None
            return quality, latency
        except (KeyError, IndexError, TypeError, ValueError, OSError):
            return None
