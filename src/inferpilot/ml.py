"""Leakage-aware Phase 4 training infrastructure.

This module intentionally refuses to train on too little data. It provides the
feature, split, metric, and artifact contracts; real training remains blocked
until enough paired live observations are available.
"""

import hashlib
import json
import math
import platform
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


class TrainingBlockedError(RuntimeError):
    """Raised when optional ML dependencies or sufficient real observations are absent."""


@dataclass(frozen=True)
class TrainingConfig:
    seed: int = 20261229
    min_observations: int = 200
    test_fraction: float = 0.25
    evaluation_code_version: str = "phase4-ml-1"


@dataclass(frozen=True)
class ObservationRow:
    sample_id: str
    prompt: str
    prompt_family: str
    task_category: str
    model: str
    quality_score: float | None
    latency_ms: float | None
    complexity_label: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    estimated_cost_usd: float | None = None


def derive_complexity_label(
    prompt: str,
    task_category: str,
    input_tokens: int | None = None,
    difficulty: str | None = None,
) -> str:
    """Create a reproducible weak label from metadata and prompt size.

    These labels are annotation proxies, not human ground truth. They are suitable for
    infrastructure smoke tests and must be reported as heuristic labels in experiments.
    """
    if difficulty:
        normalized = difficulty.strip().lower()
        if normalized in {"easy", "medium", "hard"}:
            return normalized
    tokens = input_tokens or max(1, math.ceil(len(prompt) / 4))
    score = 0
    if tokens >= 80:
        score += 1
    if tokens >= 180:
        score += 1
    if (
        task_category == "mathematical_reasoning"
        and sum(prompt.count(mark) for mark in "=+-*/") >= 4
    ):
        score += 1
    if task_category == "instruction_following" and prompt.lower().count(" and ") >= 2:
        score += 1
    return "hard" if score >= 2 else "medium" if score == 1 else "easy"


def lexical_features(prompt: str, input_tokens: int | None = None) -> dict[str, float]:
    words = prompt.split()
    return {
        "char_count": float(len(prompt)),
        "word_count": float(len(words)),
        "input_tokens": float(input_tokens or max(1, math.ceil(len(prompt) / 4))),
        "sentence_count": float(max(1, sum(prompt.count(mark) for mark in ".!?"))),
        "digit_count": float(sum(character.isdigit() for character in prompt)),
        "question_count": float(prompt.count("?")),
        "code_marker_count": float(
            sum(prompt.count(marker) for marker in ("```", "def ", "class "))
        ),
        "mean_word_length": float(sum(map(len, words)) / len(words)) if words else 0.0,
    }


def group_split(
    rows: Sequence[ObservationRow], test_fraction: float, seed: int
) -> tuple[list[int], list[int]]:
    """Split by prompt family so paraphrase families cannot cross partitions."""
    if not 0 < test_fraction < 1:
        raise ValueError("test_fraction must be between 0 and 1")
    groups = sorted({row.prompt_family for row in rows})
    if len(groups) < 2:
        raise TrainingBlockedError("at least two prompt families are required for a held-out split")
    import random

    random.Random(seed).shuffle(groups)
    test_count = max(1, math.ceil(len(groups) * test_fraction))
    test_groups = set(groups[:test_count])
    train = [index for index, row in enumerate(rows) if row.prompt_family not in test_groups]
    test = [index for index, row in enumerate(rows) if row.prompt_family in test_groups]
    return train, test


def dataset_fingerprint(rows: Sequence[ObservationRow]) -> str:
    digest = hashlib.sha256()
    for row in sorted(rows, key=lambda item: item.sample_id):
        digest.update(json.dumps(asdict(row), sort_keys=True).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def _require_sklearn() -> dict[str, Any]:
    try:
        from joblib import dump
        from scipy.sparse import hstack
        from sklearn.ensemble import GradientBoostingClassifier, RandomForestRegressor
        from sklearn.feature_extraction import DictVectorizer
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression, Ridge
        from sklearn.metrics import (
            accuracy_score,
            brier_score_loss,
            f1_score,
            mean_absolute_error,
            mean_squared_error,
        )
    except ImportError as exc:
        raise TrainingBlockedError(
            "install the optional ML dependencies with pip install '.[ml]'"
        ) from exc
    return {
        "dump": dump,
        "hstack": hstack,
        "GradientBoostingClassifier": GradientBoostingClassifier,
        "RandomForestRegressor": RandomForestRegressor,
        "DictVectorizer": DictVectorizer,
        "TfidfVectorizer": TfidfVectorizer,
        "LogisticRegression": LogisticRegression,
        "Ridge": Ridge,
        "accuracy_score": accuracy_score,
        "brier_score_loss": brier_score_loss,
        "mean_absolute_error": mean_absolute_error,
        "mean_squared_error": mean_squared_error,
        "f1_score": f1_score,
    }


def train(
    rows: Sequence[ObservationRow],
    output_dir: str,
    config: TrainingConfig = TrainingConfig(),
) -> dict[str, Any]:
    """Train complexity, quality, and latency baselines when data is sufficient."""
    if len(rows) < config.min_observations:
        raise TrainingBlockedError(
            f"need at least {config.min_observations} real observations; received {len(rows)}"
        )
    if any(row.quality_score is None or row.latency_ms is None for row in rows):
        raise TrainingBlockedError("all observations need quality_score and latency_ms")
    train_indices, test_indices = group_split(rows, config.test_fraction, config.seed)
    labels = [row.complexity_label for row in rows]
    if any(label is None for label in labels) or len(set(labels)) < 2:
        raise TrainingBlockedError("complexity training needs at least two labeled classes")
    tools = _require_sklearn()
    tfidf = tools["TfidfVectorizer"](ngram_range=(1, 2), min_df=1, max_features=4000)
    categories = tools["DictVectorizer"](sparse=True)
    numerics = tools["DictVectorizer"](sparse=True)
    train_rows = [rows[index] for index in train_indices]
    test_rows = [rows[index] for index in test_indices]
    text_matrix = tfidf.fit_transform([row.prompt for row in train_rows])
    test_text_matrix = tfidf.transform([row.prompt for row in test_rows])
    categorical_matrix = categories.fit_transform(
        [{"task_category": row.task_category, "model": row.model} for row in train_rows]
    )
    test_categorical_matrix = categories.transform(
        [{"task_category": row.task_category, "model": row.model} for row in test_rows]
    )
    numeric_matrix = numerics.fit_transform([lexical_features(row.prompt) for row in train_rows])
    test_numeric_matrix = numerics.transform([lexical_features(row.prompt) for row in test_rows])
    train_x = tools["hstack"]([text_matrix, categorical_matrix, numeric_matrix]).tocsr()
    test_x = tools["hstack"](
        [test_text_matrix, test_categorical_matrix, test_numeric_matrix]
    ).tocsr()
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    complexity_y = [str(labels[index]) for index in range(len(rows))]
    complexity_logistic = tools["LogisticRegression"](
        max_iter=2000, tol=1e-3, random_state=config.seed
    )
    complexity_logistic.fit(train_x, [complexity_y[index] for index in train_indices])
    complexity_gradient = tools["GradientBoostingClassifier"](random_state=config.seed)
    complexity_gradient.fit(train_x.toarray(), [complexity_y[index] for index in train_indices])
    quality_y: list[float] = []
    latency_y: list[float] = []
    for row in rows:
        if row.quality_score is None or row.latency_ms is None:
            raise TrainingBlockedError("all observations need quality_score and latency_ms")
        quality_y.append(float(row.quality_score))
        latency_y.append(float(row.latency_ms))
    quality_model = tools["Ridge"](alpha=1.0)
    quality_model.fit(train_x, [quality_y[index] for index in train_indices])
    latency_ridge = tools["Ridge"](alpha=1.0)
    latency_ridge.fit(train_x, [latency_y[index] for index in train_indices])
    latency_forest = tools["RandomForestRegressor"](
        n_estimators=100, random_state=config.seed, n_jobs=1
    )
    latency_forest.fit(train_x.toarray(), [latency_y[index] for index in train_indices])
    quality_pred = quality_model.predict(test_x)
    latency_pred = latency_ridge.predict(test_x)
    latency_forest_pred = latency_forest.predict(test_x.toarray())
    complexity_prob = complexity_logistic.predict_proba(test_x)
    complexity_pred = complexity_logistic.predict(test_x)
    complexity_true = [complexity_y[index] for index in test_indices]
    quality_true = [quality_y[index] for index in test_indices]
    latency_true = [latency_y[index] for index in test_indices]
    majority_label = max(
        {
            label: sum(complexity_y[index] == label for index in train_indices)
            for label in set(labels)
        },
        key=lambda label: sum(complexity_y[index] == label for index in train_indices),
    )
    train_quality_mean = sum(quality_y[index] for index in train_indices) / len(train_indices)
    train_latency_mean = sum(latency_y[index] for index in train_indices) / len(train_indices)
    metrics = {
        "dataset_fingerprint": dataset_fingerprint(rows),
        "train_observations": len(train_indices),
        "test_observations": len(test_indices),
        "held_out_prompt_families": sorted({rows[index].prompt_family for index in test_indices}),
        "complexity_logistic_accuracy": tools["accuracy_score"](complexity_true, complexity_pred),
        "complexity_majority_accuracy": tools["accuracy_score"](
            complexity_true, [majority_label] * len(complexity_true)
        ),
        "complexity_logistic_f1_weighted": tools["f1_score"](
            complexity_true, complexity_pred, average="weighted"
        ),
        "complexity_logistic_brier": tools["brier_score_loss"](
            [
                complexity_true[index] == complexity_logistic.classes_[0]
                for index in range(len(complexity_true))
            ],
            complexity_prob[:, 0],
        )
        if len(complexity_logistic.classes_) == 2
        else None,
        "complexity_gradient_accuracy": tools["accuracy_score"](
            complexity_true, complexity_gradient.predict(test_x.toarray())
        ),
        "quality_mae": tools["mean_absolute_error"](quality_true, quality_pred),
        "quality_rmse": tools["mean_squared_error"](quality_true, quality_pred) ** 0.5,
        "quality_mean_baseline_mae": tools["mean_absolute_error"](
            quality_true, [train_quality_mean] * len(quality_true)
        ),
        "quality_residual_std": float(
            math.sqrt(
                sum(
                    (quality_true[position] - quality_pred[position]) ** 2
                    for position in range(len(test_indices))
                )
                / max(1, len(test_indices) - 1)
            )
        ),
        "latency_ridge_mae": tools["mean_absolute_error"](latency_true, latency_pred),
        "latency_ridge_rmse": tools["mean_squared_error"](latency_true, latency_pred) ** 0.5,
        "latency_forest_mae": tools["mean_absolute_error"](latency_true, latency_forest_pred),
        "latency_mean_baseline_mae": tools["mean_absolute_error"](
            latency_true, [train_latency_mean] * len(latency_true)
        ),
        "latency_residual_std_ms": float(
            math.sqrt(
                sum(
                    (latency_true[position] - latency_pred[position]) ** 2
                    for position in range(len(test_indices))
                )
                / max(1, len(test_indices) - 1)
            )
        ),
        "config": asdict(config),
    }
    bundle = {
        "tfidf": tfidf,
        "categories": categories,
        "numerics": numerics,
        "complexity_logistic": complexity_logistic,
        "complexity_gradient": complexity_gradient,
        "quality_ridge": quality_model,
        "latency_ridge": latency_ridge,
        "latency_forest": latency_forest,
        "metrics": metrics,
    }
    tools["dump"](bundle, output / "models.joblib")
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    manifest = {
        "artifact": "models.joblib",
        "dataset_fingerprint": metrics["dataset_fingerprint"],
        "training_config": asdict(config),
        "python_version": sys.version,
        "platform": platform.platform(),
        "train_observations": metrics["train_observations"],
        "test_observations": metrics["test_observations"],
        "metrics_file": "metrics.json",
    }
    (output / "training_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return metrics
