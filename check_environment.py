"""Read-only project self-check used before a demo or a clean install."""
from __future__ import annotations

import importlib.metadata
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from dataset_contract import load_dataset


PACKAGES = ("duckdb", "pandas", "scikit-learn", "mlxtend", "langgraph", "langchain-openai")


def main() -> int:
    failures: list[str] = []
    print(f"Python: {sys.executable}")
    print(f"Project: {ROOT}")
    for package in PACKAGES:
        try:
            print(f"{package}: {importlib.metadata.version(package)}")
        except importlib.metadata.PackageNotFoundError:
            failures.append(f"missing package: {package}")
    for config in sorted((ROOT / "configs" / "datasets").glob("*.json")):
        dataset = load_dataset(config.stem)
        errors = dataset.validate()
        print(f"dataset {config.stem}: {'OK' if not errors else 'FAIL'}")
        failures.extend(errors)
    key = os.getenv("DEEPSEEK_API_KEY")
    print(f"DEEPSEEK_API_KEY: {'configured' if key else 'missing'}")
    if failures:
        print("\n".join(f"ERROR: {failure}" for failure in failures))
        return 1
    print("Environment check passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
