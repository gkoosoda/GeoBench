import argparse
import hashlib
import platform
from datetime import datetime, timezone
from time import perf_counter
from importlib.metadata import version
import json
import math
from pathlib import Path

from datasets.loader import dataset_counts, load_snapshot
from evaluation.extract import extract_final_answer
from evaluation.numerical import evaluate_numerical
from evaluation.statistics import calculate_statistics
from evaluation.storage import RESULTS_DIR, save_results
from models.gigachat_client import ClientError, ask_gigachat, configured_model

ROOT = Path(__file__).resolve().parent
PROMPT_VERSION = "numerical-0.2"
DATASET_PATH = Path(__file__).resolve().parent / "datasets" / "geophysics.jsonl"


def build_prompt(task: dict) -> str:
    """Не передаёт модели эталон и допустимую ошибку."""
    unit = task["expected_answer"]["unit"]
    return (
        f"{task['question']}\nПокажи формулу и решение. Единица ответа: {unit}. "
        "Коэффициент пористости выражай в долях единицы. "
        "В промежуточных расчётах не округляй. Сохрани минимум четыре значащие цифры для приближённых результатов. Последняя строка ответа должна начинаться с FINAL_ANSWER: "
        "и содержать после двоеточия один пробел и только вычисленное число "
        "с десятичной точкой без единиц измерения. Используй эту метку ровно один раз. "
        "Не оборачивай строку в Markdown, не используй блоки кода, кавычки "
        "или текстовые заполнители. После числа ничего не добавляй."
    )


def main(argv: list[str] | None = None) -> int:
    """Проверяет выборку и только с --live запускает эксперимент."""
    parser = argparse.ArgumentParser(description="GeoBench", allow_abbrev=False)
    parser.add_argument("--dataset", type=Path, default=DATASET_PATH)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--model")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--task-id", action="append")
    parser.add_argument("--temperature", type=float)
    parser.add_argument("--max-tokens", type=int)
    parser.add_argument(
        "--live", action="store_true", help="Выполнить реальные запросы"
    )
    parser.add_argument("--repeats", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--expect-sha256", help="Ожидаемая SHA-256 полного JSONL")
    parser.add_argument("--model-version", help="Версия, подтверждённая поставщиком")
    args = parser.parse_args(argv)
    for value in (args.limit, args.max_tokens):
        if value is not None and value <= 0:
            parser.error("--limit и --max-tokens должны быть положительными")
    if args.temperature is not None and (
        not math.isfinite(args.temperature) or args.temperature < 0
    ):
        parser.error("Некорректная температура")
    try:
        dataset, dataset_info = load_snapshot(args.dataset)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))
    if args.expect_sha256 and args.expect_sha256.lower() != dataset_info["sha256"]:
        parser.error("SHA-256 differs from study plan")
    print(
        f"Загружено задач: {len(dataset)}",
        json.dumps(dataset_counts(dataset), ensure_ascii=False),
    )
    tasks = [task for task in dataset if task["type"] == "numerical"]
    if args.task_id:
        unknown = set(args.task_id) - {task["id"] for task in tasks}
        if unknown:
            parser.error(f"Нет численных задач с ID {sorted(unknown)}")
        tasks = [task for task in tasks if task["id"] in args.task_id]
    tasks = tasks[: args.limit]
    print(f"Выбрано численных задач: {len(tasks)}", *(task["id"] for task in tasks))
    print(
        "SHA-256:",
        dataset_info["sha256"],
        "Повторов:",
        args.repeats,
        "План вызовов:",
        len(tasks) * args.repeats,
    )
    if not args.live or not tasks:
        print("Запросов нет. Для эксперимента нужны численные задачи и --live.")
        return 0

    model = configured_model(args.model)
    options = {"temperature": args.temperature, "max_tokens": args.max_tokens}
    results, failures = [], []
    for repeat in range(1, args.repeats + 1):
        for task in tasks:
            prompt = build_prompt(task)
            attempt = dict(
                repeat=repeat,
                prompt=prompt,
                started_utc=datetime.now(timezone.utc).isoformat(),
            )
            started = perf_counter()
            try:
                text, response = ask_gigachat(
                    prompt, live=args.live, model=model, **options
                )
            except ClientError as error:
                failures.append(
                    {
                        **attempt,
                        "elapsed_s": perf_counter() - started,
                        "task_id": task["id"],
                        "error": str(error),
                        "error_category": "api",
                        "unit": task["expected_answer"]["unit"],
                        **{
                            k: task[k]
                            for k in (
                                "category",
                                "difficulty",
                                "domain",
                                "competency_level",
                                "subcategory",
                            )
                            if k in task
                        },
                    }
                )
                print(task["id"], error)
                continue
            elapsed = perf_counter() - started
            row = evaluate_numerical(task, extract_final_answer(text), text)
            row.update(
                **attempt,
                elapsed_s=elapsed,
                sdk_response=response,
                usage=response.get("usage"),
                reported_model=response.get("model"),
            )
            results.append(row)

    stats = calculate_statistics(results, failures)
    path = save_results(
        results,
        stats,
        model,
        args.results_dir,
        parameters=options,
        selected_count=len(tasks),
        api_errors=failures,
        dataset=dataset_info,
        selected_ids=[t["id"] for t in tasks],
        task_snapshot=tasks,
        prompt_version=PROMPT_VERSION,
        model_version=args.model_version,
        repeats=args.repeats,
        provider="GigaChat",
        python=platform.python_version(),
        sdk_version=version("gigachat"),
        code_sha256={
            f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest()
            for f in (
                "main.py",
                "evaluation/extract.py",
                "evaluation/numerical.py",
                "evaluation/statistics.py",
                "evaluation/diagnostics.py",
                "models/gigachat_client.py",
                "datasets/loader.py",
                "datasets/schema.py",
                "datasets/releases.py",
                "evaluation/storage.py",
            )
        },
    )
    accuracy = f"{stats['accuracy']:.2f}%" if stats["total"] else "нет ответов"
    print(
        f"Покрытие API: {stats['api_successes']}/{stats['api_requests']} "
        f"({stats['api_coverage']:.2f}%). Accuracy: {accuracy}"
    )
    print(
        f"Ответов: {stats['total']}, верных: {stats['correct']}, ошибок API: {len(failures)}, "
        f"ошибок разбора: {stats['parse_errors']}, неверных чисел: {stats['numerical_errors']}"
    )
    print(f"Результаты: {path}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
