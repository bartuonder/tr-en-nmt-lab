"""Summarize a training run from the files it wrote."""

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml


def summarize_run(
    run_dir: Path,
    plan: Sequence[int] = (),
    gpu_log: Path | None = None,
    evaluations: Mapping[str, Path] | None = None,
) -> dict[str, Any]:
    """Collect speed, memory and quality of a run and extrapolate to planned update counts."""
    run = _read_json(run_dir / "run.json")
    # Written only when a run reaches its last update.
    summary_path = run_dir / "summary.json"
    summary = _read_json(summary_path) if summary_path.exists() else None
    config = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
    records = read_records(run_dir)
    train, valid = latest_records(records, "train"), latest_records(records, "valid")
    # The first interval includes warm-up, so it is left out when there are others.
    previous = [record["update"] for record in train]
    intervals = list(zip(previous[:-1], train[1:], strict=True)) or [(0, train[0])]
    updates = [record["update"] - start for start, record in intervals]
    seconds = [
        count / record["updates_per_second"]
        for count, (_, record) in zip(updates, intervals, strict=True)
    ]

    def rate(key: str) -> float:
        amounts = (record[key] * time for (_, record), time in zip(intervals, seconds, strict=True))
        return sum(amounts) / sum(seconds)

    speed = sum(updates) / sum(seconds)
    epochs_per_update = train[-1]["epoch"] / train[-1]["update"]
    validation_seconds = sum(record["seconds"] for record in valid) / len(valid)
    result = {
        "run_dir": str(run_dir),
        "seed": run["seed"],
        "parameters": run["parameters"],
        "sessions": run["sessions"],
        "config": config,
        "completed": summary is not None,
        "summary": summary,
        "updates": train[-1]["update"],
        "epochs": train[-1]["epoch"],
        "updates_per_second": speed,
        "target_tokens_per_second": rate("target_tokens_per_second"),
        "tokens_per_second": rate("tokens_per_second"),
        "validation": {"count": len(valid), "mean_seconds": validation_seconds, "final": valid[-1]},
        "checkpoint_bytes": {
            path.name: path.stat().st_size
            for path in sorted((run_dir / "checkpoints").glob("*.pt"))
        },
    }
    if plan:
        every = config["validation"]["every"]
        result["extrapolation"] = [
            {
                "updates": count,
                "epochs": count * epochs_per_update,
                "training_hours": count / speed / 3600,
                "validation_hours": count / every * validation_seconds / 3600,
                "total_hours": (count / speed + count / every * validation_seconds) / 3600,
            }
            for count in plan
        ]
    if gpu_log is not None:
        result["gpu_memory_used_mib"] = _gpu_memory(gpu_log)
    if evaluations:
        result["evaluations"] = {name: _read_json(path) for name, path in evaluations.items()}
    return result


def read_records(run_dir: Path) -> list[dict[str, Any]]:
    """Return every line of ``metrics.jsonl`` in the order written."""
    text = (run_dir / "metrics.jsonl").read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines()]


def latest_records(records: Sequence[dict[str, Any]], kind: str) -> list[dict[str, Any]]:
    """Return one record per update, in update order.

    A resumed run repeats the updates after its checkpoint; the later record counts.
    """
    latest = {record["update"]: record for record in records if record["kind"] == kind}
    return [latest[update] for update in sorted(latest)]


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _gpu_memory(log: Path) -> dict[str, int]:
    """Read ``nvidia-smi --query-gpu=timestamp,memory.used,... --format=csv`` samples."""
    lines = log.read_text(encoding="utf-8").splitlines()[1:]
    used = [int(line.split(",")[1].split()[0]) for line in lines if line.count(",") >= 2]
    return {"first_sample": used[0], "max": max(used), "samples": len(used)}
