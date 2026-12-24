import json
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"


def save_results(results: list[dict], statistics: dict, model_name: str,
                 results_dir: Path = RESULTS_DIR, **metadata) -> Path:
    """Записывает отдельный файл эксперимента без замены старых запусков."""
    now = datetime.now(timezone.utc)
    data = {
        "model": model_name,
        "timestamp": now.isoformat(),
        "statistics": statistics,
        "results": results,
        **metadata,
    }
    content = json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False)
    results_dir.mkdir(parents=True, exist_ok=True)
    path = results_dir / f"run_{now:%Y%m%dT%H%M%SZ}_{uuid4().hex}.json"
    with path.open("x", encoding="utf-8") as file:
        file.write(content + "\n")
    return path
