"""Сохраняет отчёты об обучении и сводит результаты независимых запусков."""

import argparse
import json
import math
import statistics
from collections.abc import Iterable
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.pinn.build import Built


def _json_value(value):
    if isinstance(value, dict):
        return {key: _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def save_training_reports(built: Built, output_dir: str | Path) -> None:
    for label, node in built.trained.items():
        training = node.results["model"].meta.get("training")
        if training is None or label in built.loaded:
            continue
        output = Path(output_dir)
        output.mkdir(parents=True, exist_ok=True)
        path = output / f"{label}-{training['run_id']}.json"
        content = json.dumps(_json_value(training), ensure_ascii=False, indent=2, allow_nan=False)
        with TemporaryDirectory(prefix=".training-", dir=output) as directory:
            staged = Path(directory) / path.name
            staged.write_text(content + "\n", encoding="utf-8")
            staged.replace(path)


def summarize_training(reports: Iterable[dict]) -> dict[str, int | float | None]:
    """Вычисляет статистики для одной группы сопоставимых отчётов."""
    runs: dict[str, float] = {}
    for report in reports:
        run_id = report["run_id"]
        elapsed = report["training_statistics"]["training_time"]
        if not math.isfinite(elapsed) or elapsed < 0:
            raise ValueError(f"invalid training_time for run {run_id}: {elapsed}")
        if runs.setdefault(run_id, elapsed) != elapsed:
            raise ValueError(f"conflicting training times for run {run_id}")
    if not runs:
        raise ValueError("training summary requires at least one run")
    times = list(runs.values())
    return {
        "run_count": len(times),
        "mean": statistics.mean(times),
        "stdev": statistics.stdev(times) if len(times) > 1 else None,
        "median": statistics.median(times),
        "min": min(times),
        "max": max(times),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Сводка времени сопоставимых запусков в секундах.")
    parser.add_argument("reports", nargs="+", type=Path, metavar="REPORT.json")
    args = parser.parse_args()
    reports = (json.loads(path.read_text(encoding="utf-8")) for path in args.reports)
    print(json.dumps(summarize_training(reports), indent=2))


if __name__ == "__main__":
    main()
