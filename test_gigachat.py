"""Ручная интеграционная проверка на одной задаче исходного датасета."""
import argparse

from main import main


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--live", action="store_true", required=True)
    parser.parse_args()
    raise SystemExit(main(["--live", "--task-id", "petro_001", "--limit", "1"]))
