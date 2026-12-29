"""Objective task evaluators."""

import ast
import multiprocessing
import re
import subprocess
import sys
import tempfile
from multiprocessing.queues import Queue
from pathlib import Path
from typing import Any

from inferpilot.datasets.schema import EvaluationSample


def normalize_answer(value: str) -> str:
    return re.sub(r"\s+", " ", value.strip().lower())


def exact_match(prediction: str, reference: str) -> float:
    return float(normalize_answer(prediction) == normalize_answer(reference))


def math_answer_match(prediction: str, reference: str) -> float:
    def final_number(value: str) -> str:
        matches = re.findall(r"[-+]?\d+(?:\.\d+)?", value.replace(",", ""))
        return matches[-1] if matches else normalize_answer(value)

    return float(final_number(prediction) == final_number(reference))


def multiple_choice_accuracy(prediction: str, reference: str) -> float:
    match = re.search(r"\b([ABCD])\b", prediction.upper())
    return float(match is not None and match.group(1) == reference.strip().upper())


def instruction_following_score(prediction: str, reference: str) -> float:
    """Conservative checks for the common IFEval constraint types."""
    try:
        constraints: dict[str, Any] = __import__("json").loads(reference)
    except Exception:
        return 0.0
    checks: list[bool] = []
    if "num_words" in constraints:
        checks.append(len(prediction.split()) >= int(constraints["num_words"]))
    if "keyword" in constraints:
        checks.append(str(constraints["keyword"]).lower() in prediction.lower())
    if "num_sentences" in constraints:
        checks.append(len(re.findall(r"[.!?]+", prediction)) == int(constraints["num_sentences"]))
    return sum(checks) / len(checks) if checks else 0.0


def _sandbox_worker(code: str, test_code: str, entry_point: str, result: Queue[bool]) -> None:
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "candidate.py"
        path.write_text(code + "\n" + test_code + f"\ncheck({entry_point})\n", encoding="utf-8")
        try:
            ast.parse(path.read_text(encoding="utf-8"))
            completed = subprocess.run(
                [sys.executable, "-I", str(path)],
                cwd=directory,
                capture_output=True,
                text=True,
                timeout=3,
                env={"PATH": "/usr/bin:/bin"},
            )
            result.put(completed.returncode == 0)
        except (SyntaxError, subprocess.TimeoutExpired, OSError):
            result.put(False)


def safe_code_execution(code: str, test_code: str, entry_point: str) -> float:
    """Run generated code in a short-lived isolated process, never in the API process."""
    queue: multiprocessing.Queue[bool] = multiprocessing.Queue()
    process = multiprocessing.Process(
        target=_sandbox_worker, args=(code, test_code, entry_point, queue)
    )
    process.start()
    process.join(timeout=5)
    if process.is_alive():
        process.kill()
        process.join()
        return 0.0
    return float(queue.get_nowait()) if not queue.empty() else 0.0


def evaluate_sample(sample: EvaluationSample, prediction: str) -> float:
    if sample.evaluation_method == "math_final_answer":
        return math_answer_match(prediction, sample.reference_answer or "")
    if sample.evaluation_method == "multiple_choice":
        return multiple_choice_accuracy(prediction, sample.reference_answer or "")
    if sample.evaluation_method == "instruction_checks":
        return instruction_following_score(prediction, sample.reference_answer or "")
    if sample.evaluation_method == "safe_code_execution":
        test_code = str(sample.metadata.get("test", sample.reference_answer or ""))
        entry_point = str(sample.metadata.get("entry_point", ""))
        if not test_code or not entry_point:
            raise ValueError("HumanEval sample is missing test code or entry point")
        return safe_code_execution(prediction, test_code, entry_point)
    return exact_match(prediction, sample.reference_answer or "")
