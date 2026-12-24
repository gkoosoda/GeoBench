from decimal import Decimal


def evaluate_numerical(
    task: dict, model_answer: float | None, raw_response: str | None = None
) -> dict:
    """Проверяет конечное число, не оценивая ход решения."""
    expected = task["expected_answer"]
    correct_answer = expected["value"]
    tolerance = task["tolerance"]
    error = None
    if model_answer is not None:
        # Вычитаем десятичные значения без артефактов двоичного представления.
        error = float(abs(Decimal(str(model_answer)) - Decimal(str(correct_answer))))
    return {
        "task_id": task["id"],
        "error_categories": [],
        **{
            k: task[k]
            for k in ("competency_level", "domain", "subcategory")
            if k in task
        },
        "category": task["category"],
        "difficulty": task["difficulty"],
        "unit": expected["unit"],
        "quantity": expected["quantity"],
        "reference_formula": task["reference_formula"],
        "solution_steps": task["solution_steps"],
        "assumptions": task["assumptions"],
        "source": task["source"],
        "raw_response": raw_response,
        "model_answer": model_answer,
        "correct_answer": correct_answer,
        "tolerance": tolerance,
        "absolute_error": error,
        "parse_error": model_answer is None,
        "numerical_error": error is not None and error > tolerance,
        "is_correct": error is not None and error <= tolerance,
    }
