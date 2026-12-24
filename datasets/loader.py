from .schema import validate_extensions
from .releases import identity, verify_records
from io import StringIO
import json
import math
from collections import Counter
from pathlib import Path

REQUIRED_FIELDS = {
    "id",
    "category",
    "difficulty",
    "type",
    "question",
    "expected_answer",
}
VALID_TYPES = {"numerical", "conceptual"}
VALID_DIFFICULTIES = {"easy", "medium", "hard"}


def _text(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _number(value: object) -> bool:
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def _validate(record: dict) -> None:
    if not isinstance(record, dict):
        raise ValueError("ожидался JSON-объект")
    missing = REQUIRED_FIELDS - record.keys()
    if missing:
        raise ValueError(f"отсутствуют поля {sorted(missing)}")
    for key in REQUIRED_FIELDS - {"expected_answer"}:
        if not _text(record[key]):
            raise ValueError(f"{key} должно быть непустой строкой")
    if record["type"] not in VALID_TYPES:
        raise ValueError("неизвестный тип задачи")
    if record["difficulty"] not in VALID_DIFFICULTIES:
        raise ValueError("неизвестная сложность")

    answer = record["expected_answer"]
    if record["type"] == "numerical":
        if not isinstance(answer, dict) or not _number(answer.get("value")):
            raise ValueError("некорректный численный ответ")
        for key in ("unit", "quantity"):
            if not _text(answer.get(key)):
                raise ValueError(f"expected_answer.{key} должно быть непустой строкой")
        for key in ("reference_formula", "source"):
            if not _text(record.get(key)):
                raise ValueError(f"{key} должно быть непустой строкой")
        for key in ("solution_steps", "assumptions"):
            items = record.get(key)
            if not isinstance(items, list) or not items or not all(map(_text, items)):
                raise ValueError(f"{key} должен быть непустым списком непустых строк")
        if not _number(record.get("tolerance")) or record["tolerance"] < 0:
            raise ValueError("нужна неотрицательная конечная погрешность")
    else:
        if not _text(answer):
            raise ValueError("ожидался текстовый ответ")
        rubric = record.get("rubric")
        if not isinstance(rubric, list) or not rubric or not all(map(_text, rubric)):
            raise ValueError("нужен непустой список текстовых критериев")


def _unique(items):
    obj = {}
    for key, value in items:
        if key in obj:
            raise ValueError(f"Повтор поля {key}")
        obj[key] = value
    return obj


def load_dataset(path: Path) -> list[dict]:
    return load_snapshot(path)[0]


def load_snapshot(path: Path) -> tuple[list[dict], dict]:
    """Проверяет весь JSONL до выбора задач для эксперимента."""
    records = []
    seen_ids = set()
    raw = Path(path).read_bytes()
    info = identity(path, raw)
    with StringIO(raw.decode("utf-8-sig")) as file:
        for line_number, line in enumerate(file, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line, object_pairs_hook=_unique)
                json.dumps(record, allow_nan=False)
                _validate(record)
                validate_extensions(record)
                task_id = record["id"].strip()
                if task_id in seen_ids:
                    raise ValueError(f"повторяющийся ID {task_id}")
            except ValueError as error:
                raise ValueError(f"Строка {line_number}: {error}") from error
            seen_ids.add(task_id)
            records.append(record)
    verify_records(path, records)
    return records, info


def dataset_counts(records: list[dict]) -> dict:
    """Считает все задачи, включая концептуальные."""
    return {
        key: dict(Counter(r[key] for r in records))
        for key in ("category", "difficulty")
    }
