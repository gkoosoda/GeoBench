from pathlib import Path

import pytest

from datasets.loader import load_dataset
from evaluation.extract import extract_final_answer
from evaluation.numerical import evaluate_numerical
from evaluation.statistics import calculate_statistics
from main import DATASET_PATH, build_prompt


def test_first_gigachat_experiment():
    path = Path(__file__).parent / "fixtures" / "gigachat_2_petro_001.txt"
    raw = path.read_text(encoding="utf-8")
    task = next(t for t in load_dataset(DATASET_PATH) if t["id"] == "petro_001")
    answer = extract_final_answer(raw)
    assert answer == 0.1231
    row = evaluate_numerical(task, answer, raw)
    assert row["correct_answer"] == 0.2 and row["tolerance"] == 0.001
    assert row["absolute_error"] == 0.0769
    assert not row["parse_error"] and row["numerical_error"] and not row["is_correct"]
    stats = calculate_statistics([row])
    assert stats["accuracy"] == 0 and stats["mae"] == 0.0769
    assert stats["mae_count"] == stats["numerical_errors"] == 1
    assert stats["parse_errors"] == 0


@pytest.mark.parametrize("text,expected", [
    ("  FINAL_ANSWER  :   -0.125  ", -0.125),
    ("Решение 2.65\r\n```text\r\n\tFINAL_ANSWER : +1.23E-4\r\n\r\n``` ", 0.000123),
    ("~~~\nFINAL_ANSWER: -2e3\n~~~", -2000),
    ("```\n2.32 / 2.65\nFINAL_ANSWER: .5\n```", 0.5),
    ("```python\nx = 12\n```\nFINAL_ANSWER: 0", 0),
    ("```\n0.1231\n```", None),
    ("```\nFINAL_ANSWER: 1\n```\nпримечание", None),
    ("```\nFINAL_ANSWER: 1\n~~~", None),
    ("FINAL_ANSWER : 1\n```\nFINAL_ANSWER: 2\n```", None),
    ("Расчёт 0.1231\nFINAL_ANSWER: <число>", None),
    ("FINAL_ANSWER: 1e-", None),
    ("FINAL_ANSWER: 0.1 0.2", None),
    ("FINAL_ANSWER: 2 м", None),
])
def test_answer_formats(text, expected):
    assert extract_final_answer(text) == expected


def test_error_categories():
    task = next(t for t in load_dataset(DATASET_PATH) if t["id"] == "petro_001")
    rows = [evaluate_numerical(task, value) for value in (None, 0.1231, 0.201)]
    assert [(r["parse_error"], r["numerical_error"], r["is_correct"]) for r in rows] == [
        (True, False, False), (False, True, False), (False, False, True),
    ]
    stats = calculate_statistics(rows)
    assert stats["parse_errors"] == stats["numerical_errors"] == 1
    assert stats["incorrect"] == stats["mae_count"] == 2


def test_prompt_does_not_suggest_answer():
    prompt = build_prompt({"question": "Пористость?", "expected_answer": {"unit": "fraction"}})
    assert prompt.count("FINAL_ANSWER:") == 1
    assert "Markdown" in prompt and "блоки кода" in prompt
    assert "<число>" not in prompt and "0.1231" not in prompt
