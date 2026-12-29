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
        constraints = __import__("json").loads(reference)
    except Exception as exc:
        raise ValueError("invalid instruction-following constraint JSON") from exc
    items: list[dict[str, Any]] = constraints if isinstance(constraints, list) else [constraints]
    checks: list[bool] = []
    sentence_count = len(re.findall(r"[^.!?\n]+[.!?]", prediction)) or (
        1 if prediction.strip() else 0
    )
    word_count = len(prediction.split())
    for item in items:
        if not item:
            checks.append(True)
        elif "forbidden_words" in item:
            checks.append(
                not any(str(word).lower() in prediction.lower() for word in item["forbidden_words"])
            )
        elif "keyword" in item:
            checks.append(str(item["keyword"]).lower() in prediction.lower())
        elif "keywords" in item:
            checks.append(all(str(word).lower() in prediction.lower() for word in item["keywords"]))
        elif "num_words" in item:
            checks.append(_relation_check(word_count, int(item["num_words"]), item.get("relation")))
        elif "num_sentences" in item:
            checks.append(
                _relation_check(sentence_count, int(item["num_sentences"]), item.get("relation"))
            )
        elif "num_highlights" in item:
            highlights = re.findall(r"(?<!\*)\*[^*\n]+\*(?!\*)", prediction)
            checks.append(len(highlights) == int(item["num_highlights"]))
        elif "num_paragraphs" in item:
            checks.append(
                len([part for part in prediction.split("\n\n") if part.strip()])
                == int(item["num_paragraphs"])
            )
        elif "num_bullets" in item:
            bullets = re.findall(r"(?m)^\s*(?:[-*+] |\d+[.)] )", prediction)
            checks.append(len(bullets) == int(item["num_bullets"]))
        elif "num_sections" in item:
            splitter = str(item.get("section_spliter", "SECTION"))
            checks.append(
                len([part for part in prediction.split(splitter) if part.strip()])
                == int(item["num_sections"])
            )
        elif "capital_frequency" in item:
            count = sum(character.isupper() for character in prediction)
            checks.append(
                _relation_check(count, int(item["capital_frequency"]), item.get("capital_relation"))
            )
        elif "let_frequency" in item:
            letter = str(item.get("letter", ""))
            count = prediction.lower().count(letter.lower()) if letter else 0
            checks.append(
                _relation_check(count, int(item["let_frequency"]), item.get("let_relation"))
            )
        elif "frequency" in item and "keyword" in item:
            count = prediction.lower().count(str(item["keyword"]).lower())
            checks.append(_relation_check(count, int(item["frequency"]), item.get("relation")))
        elif "postscript_marker" in item:
            checks.append(str(item["postscript_marker"]).lower() in prediction.lower())
        elif "language" in item:
            checks.append(_language_heuristic(prediction, str(item["language"])))
        elif "first_word" in item:
            checks.append(
                prediction.strip().split(maxsplit=1)[0].lower() == str(item["first_word"]).lower()
            )
        elif "end_phrase" in item:
            checks.append(prediction.rstrip().lower().endswith(str(item["end_phrase"]).lower()))
        else:
            raise ValueError(f"unsupported instruction constraint: {sorted(item)}")
    if not checks:
        raise ValueError("instruction-following sample has no constraints")
    return sum(checks) / len(checks)


def _relation_check(actual: int, expected: int, relation: str | None) -> bool:
    if relation in {"less than", "at most"}:
        return actual <= expected if relation == "at most" else actual < expected
    if relation in {"greater than", "at least"}:
        return actual >= expected if relation == "at least" else actual > expected
    return actual == expected


def _language_heuristic(prediction: str, language: str) -> bool:
    """Conservative script/marker check for IFEval's common language constraints."""
    if language == "ko":
        return bool(re.search(r"[가-힣]", prediction))
    if language == "ur":
        return bool(re.search(r"[\u0600-\u06ff]", prediction))
    if language == "de":
        markers = {" der ", " die ", " das ", " und ", " ist ", " für "}
        lowered = f" {prediction.lower()} "
        return any(marker in lowered for marker in markers)
    raise ValueError(f"unsupported language constraint: {language}")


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
