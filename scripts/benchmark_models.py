"""Measure the wall-clock execution time of every evaluation model."""

import argparse
import csv
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import TypedDict

from config import paths
from scripts.main import EVALUATION_MODELS_INFO


class BenchmarkResult(TypedDict):
    model: str
    display_name: str
    stage: str
    status: str
    started_at: str
    finished_at: str
    elapsed_seconds: float
    error: str


# Models with a training script (`train()`) have their training and evaluation timed separately
STAGES = {"training": "train", "evaluation": "main"}


def _save_results(output_path: Path, results: list[BenchmarkResult]) -> None:
    """Persist the current results after each stage."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_suffix(f"{output_path.suffix}.tmp")
    with temporary_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=BenchmarkResult.__annotations__)
        writer.writeheader()
        writer.writerows(results)
    temporary_path.replace(output_path)


def _run_stage(model: str, model_info: dict, stage: str, function: Callable[[], None]) -> BenchmarkResult:
    """Run one stage of a model and measure its wall-clock time."""
    print(f"Ejecutando {model_info['display_name']} ({stage})...")
    started_at = datetime.now().astimezone()
    started = time.perf_counter()
    status, error_message = "completed", ""
    try:
        function()
    except Exception as error:  # noqa: BLE001
        status, error_message = "failed", f"{type(error).__name__}: {error}"
    elapsed = time.perf_counter() - started
    finished_at = datetime.now().astimezone()

    if status == "failed":
        print(f"  FALLÓ después de {elapsed:.3f} s: {error_message}")
    else:
        print(f"  completado en {elapsed:.3f} s")

    return {
        "model": model,
        "display_name": model_info["display_name"],
        "stage": stage,
        "status": status,
        "started_at": started_at.isoformat(timespec="seconds"),
        "finished_at": finished_at.isoformat(timespec="seconds"),
        "elapsed_seconds": round(elapsed, 3),
        "error": error_message,
    }


def benchmark_models(
    output_path: Path | None = None,
    failed_only: bool = False,
    resume: bool = False,
) -> list[BenchmarkResult]:
    """Run the training (when the model has one) and the evaluation of each model, saving a checkpoint after each."""
    results_by_stage: dict[tuple[str, str], BenchmarkResult] = {}
    if output_path is not None and output_path.exists():
        with output_path.open(newline="", encoding="utf-8") as file:
            for row in csv.DictReader(file):
                stage = row.get("stage") or "evaluation"
                results_by_stage[(row["model"], stage)] = {
                    "model": row["model"],
                    "display_name": row["display_name"],
                    "stage": stage,
                    "status": row["status"],
                    "started_at": row.get("started_at", ""),
                    "finished_at": row.get("finished_at", ""),
                    "elapsed_seconds": float(row["elapsed_seconds"]),
                    "error": row.get("error", ""),
                }

    for model, model_info in EVALUATION_MODELS_INFO.items():
        for stage, function_name in STAGES.items():
            function = getattr(model_info["script"], function_name, None)
            if function is None:
                continue

            previous_result = results_by_stage.get((model, stage))
            if failed_only and (previous_result is None or previous_result["status"] != "failed"):
                print(f"Omitiendo {model_info['display_name']} ({stage}): no está marcado como fallido.")
                continue
            if resume and previous_result is not None and previous_result["status"] == "completed":
                print(f"Omitiendo {model_info['display_name']} ({stage}): ya está completado.")
                continue

            result = _run_stage(model, model_info, stage, function)
            results_by_stage[(model, stage)] = result
            if output_path is not None:
                _save_results(output_path, list(results_by_stage.values()))

            # The evaluation needs the trained model, so it is skipped when the training fails
            if stage == "training" and result["status"] == "failed":
                break

    return list(results_by_stage.values())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=paths.OUTPUT_DIR / "model_runtime_benchmark.csv",
        help="CSV path for the measured times.",
    )
    parser.add_argument(
        "--failed-only",
        action="store_true",
        help="Run only models marked as failed in the existing CSV.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip models already marked as completed in the existing CSV.",
    )
    args = parser.parse_args()
    benchmark_models(args.output, failed_only=args.failed_only, resume=args.resume)
