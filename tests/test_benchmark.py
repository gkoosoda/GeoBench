import json

import pytest

from datasets.loader import dataset_counts, load_dataset
from evaluation.extract import extract_final_answer
from evaluation.numerical import evaluate_numerical
from evaluation.statistics import calculate_statistics
from evaluation.storage import save_results
from main import DATASET_PATH


@pytest.fixture
def task():
    return {
        "id": "one", "category": "rock", "difficulty": "medium",
        "type": "numerical", "question": "Пористость?",
        "expected_answer": {"value": 0.25, "unit": "fraction", "quantity": "porosity"},
        "tolerance": 0.125,
        "reference_formula": "φ = Vp / V",
        "solution_steps": ["φ = 1 / 4 = 0.25"],
        "assumptions": ["Объёмы измерены в одинаковых единицах."],
        "source": "Тестовая задача GeoBench",
    }


@pytest.mark.parametrize("key", [
    "quantity", "unit", "reference_formula", "solution_steps", "assumptions", "source",
])
@pytest.mark.parametrize("invalid", [None, " ", [], [" "], [1]])
def test_required_scientific_fields(tmp_path, task, key, invalid):
    target = task["expected_answer"] if key in ("quantity", "unit") else task
    if invalid is None:
        del target[key]
    else:
        target[key] = invalid
    path = tmp_path / "task.jsonl"
    path.write_text(json.dumps(task), encoding="utf-8")
    with pytest.raises(ValueError, match=key):
        load_dataset(path)


def test_dataset():
    rows = load_dataset(DATASET_PATH)
    assert any(row["id"] == "petro_001" for row in rows)
    assert any(row["type"] == "conceptual" and row["rubric"] for row in rows)
    for counts in dataset_counts(rows).values():
        assert sum(counts.values()) == len(rows)


@pytest.mark.parametrize("change", [
    {"id": 1}, {"category": " "}, {"question": None}, {"difficulty": []},
    {"type": "other"}, {"tolerance": -1}, {"tolerance": True},
    {"tolerance": float("inf")}, {"expected_answer": {"value": 1}},
    {"expected_answer": {"value": False, "unit": "m"}},
    {"expected_answer": {"value": float("nan"), "unit": "m"}},
    {"type": "conceptual", "expected_answer": "abc", "rubric": [2]},
    {"type": "conceptual", "expected_answer": "abc", "rubric": []},
])
def test_invalid(tmp_path, task, change):
    path = tmp_path / "data.jsonl"
    path.write_text(json.dumps(task | change), encoding="utf-8")
    with pytest.raises(ValueError, match="Строка 1"):
        load_dataset(path)


@pytest.mark.parametrize("line", ["{", "[]", "{}"])
def test_bad_line(tmp_path, line):
    path = tmp_path / "data.jsonl"
    path.write_text("\n" + line, encoding="utf-8")
    with pytest.raises(ValueError, match="Строка 2"):
        load_dataset(path)


def test_duplicate(tmp_path, task):
    path = tmp_path / "data.jsonl"
    path.write_text((json.dumps(task) + "\n") * 2, encoding="utf-8")
    with pytest.raises(ValueError, match="повторяющийся ID"):
        load_dataset(path)


@pytest.mark.parametrize("text,number", [
    ("2.65 и 1.0\r\nFINAL_ANSWER: 0.2\n", .2), ("FINAL_ANSWER: -1.2e-3", -.0012),
    (" FINAL_ANSWER: +.3E2 ", 30), ("FINAL_ANSWER: 0", 0),
    (None, None), ("", None), ("2.65", None), ("текст FINAL_ANSWER: 3", None),
    ("FINAL_ANSWER: 20%", None), ("FINAL_ANSWER: 1e999", None),
    ("FINAL_ANSWER: 1\nFINAL_ANSWER: 2", None), ("FINAL_ANSWER: 3\nтекст", None),
    ("FINAL_ANSWER: NaN", None), ("FINAL_ANSWER:\n0", None),
])
def test_extract(text, number):
    assert extract_final_answer(text) == number


def test_metrics(task):
    rows = [evaluate_numerical(task, answer) for answer in (0.125, 0.5, None)]
    assert rows[0]["absolute_error"] == 0.125 and rows[0]["is_correct"]
    assert rows[2]["absolute_error"] is None and rows[2]["model_answer"] is None
    stats = calculate_statistics(rows)
    assert stats["accuracy"] == pytest.approx(100 / 3)
    assert stats["incorrect"] == 2 and stats["parse_errors"] == 1
    assert stats["mae"] == 0.1875 and stats["mae_count"] == 2
    assert stats["by_category"]["rock"]["total"] == 3
    assert stats["by_difficulty"]["medium"]["correct"] == 1


def test_incompatible(task):
    row = evaluate_numerical(task, 0)
    stats = calculate_statistics([row, row | {"quantity": "saturation"}, row | {"unit": "%"}])
    assert stats["mae"] is None and len(stats["mae_by_quantity"]) == 3
    assert stats["by_unit"]["fraction"]["mae"] is None
    assert stats["by_unit"]["%"]["mae"] == 0.25
    unknown = row | {"quantity": None}
    assert calculate_statistics([unknown, unknown | {"task_id": "two"}])["mae"] is None


def test_empty(tmp_path):
    path = tmp_path / "empty.jsonl"
    path.touch()
    stats = calculate_statistics(load_dataset(path))
    assert stats["total"] == stats["mae_count"] == 0
    assert stats["accuracy"] is stats["mae"] is None
    assert stats["api_coverage"] is None and stats["api_requests"] == 0


def test_partial_coverage(task):
    rows = [evaluate_numerical(task | {"id": str(i)}, answer)
            for i, answer in enumerate((0.25, None, 0.5))]
    failure = {"task_id": "failed", "category": "other", "difficulty": "medium", "unit": "m"}
    stats = calculate_statistics(rows, [failure])
    assert stats["api_requests"] == 4 and stats["api_successes"] == 3
    assert stats["api_failures"] == 1 and stats["api_coverage"] == 75
    assert stats["accuracy"] == pytest.approx(100 / 3)
    assert stats["parse_errors"] == stats["numerical_errors"] == 1
    assert stats["mae_count"] == 2 and stats["mae"] == 0.125
    assert stats["by_difficulty"]["medium"]["api_coverage"] == 75
    assert stats["by_category"]["rock"]["api_coverage"] == 100
    assert stats["by_category"]["other"]["api_coverage"] == 0
    assert stats["by_unit"]["m"]["accuracy"] is None


def test_storage(tmp_path, task):
    rows = [evaluate_numerical(task, None, "нет числа")]
    stats = calculate_statistics(rows)
    assert stats["accuracy"] == 0 and stats["mae"] is None
    first, second = [save_results(rows, stats, "model", tmp_path) for _ in range(2)]
    assert first != second and second.exists()
    text = first.read_text(encoding="utf-8")
    assert "нет числа" in text and json.loads(text)["results"] == rows
