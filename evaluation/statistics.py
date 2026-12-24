from .diagnostics import error_counts
from collections import Counter, defaultdict
from statistics import fmean


def _summary(rows: list[dict], failed: int) -> dict:
    total = len(rows)
    attempts = total + failed
    correct = sum(row["is_correct"] for row in rows)
    groups = defaultdict(list)
    for row in rows:
        quantity = row["quantity"]
        key = (quantity, row["unit"], None if quantity else row["task_id"])
        errors = groups[key]
        if row["absolute_error"] is not None:
            errors.append(row["absolute_error"])

    metrics = [
        {
            "quantity": quantity,
            "unit": unit,
            "task_id": task_id,
            "mae": fmean(errors) if errors else None,
            "mae_count": len(errors),
        }
        for (quantity, unit, task_id), errors in groups.items()
    ]
    parsed = sum(m["mae_count"] for m in metrics)
    return {
        "api_requests": attempts,
        "api_success_rate": 100 * total / attempts if attempts else None,
        "accuracy_denominator": total,
        "parse_success_rate": 100 * parsed / total if total else None,
        "mae_coverage": 100 * parsed / total if total else None,
        "mae_attempt_coverage": 100 * parsed / attempts if attempts else None,
        "api_successes": total,
        "api_failures": failed,
        "api_coverage": 100 * total / attempts if attempts else None,
        "total": total,
        "correct": correct,
        "incorrect": total - correct,
        "accuracy": 100 * correct / total if total else None,
        "parse_errors": sum(row["parse_error"] for row in rows),
        "numerical_errors": sum(
            not row["parse_error"] and not row["is_correct"] for row in rows
        ),
        "mae": metrics[0]["mae"] if len(metrics) == 1 else None,
        "mae_count": sum(metric["mae_count"] for metric in metrics),
        "mae_by_quantity": metrics,
    }


def calculate_statistics(
    results: list[dict], api_errors: list[dict] | None = None
) -> dict:
    """Покрытие считается по попыткам, Accuracy по полученным ответам. Обе метрики в процентах."""
    failures = api_errors or []
    stats = _summary(results, len(failures))
    stats["error_counts"] = error_counts(results, failures)
    for field in (
        "category",
        "difficulty",
        "unit",
        "competency_level",
        "subcategory",
        "domain",
        "repeat",
    ):
        groups = defaultdict(list)
        for row in results:
            groups[str(row.get(field, "unknown"))].append(row)
        failed = Counter(str(error.get(field, "unknown")) for error in failures)
        stats[f"by_{field}"] = {
            name: _summary(groups.get(name, []), failed[name])
            for name in sorted(groups.keys() | failed.keys())
        }
    return stats
