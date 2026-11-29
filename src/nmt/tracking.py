"""Run records: console, log file, JSONL metrics and optionally Weights & Biases."""

import json
import os
from pathlib import Path
from typing import Any, Literal

from nmt.files import write_json

WandbMode = Literal["disabled", "offline", "online"]


class Tracker:
    """Only the main process owns a tracker."""

    def __init__(
        self,
        run_dir: Path,
        wandb_mode: WandbMode,
        project: str = "",
        config: dict[str, Any] | None = None,
    ) -> None:
        run_dir.mkdir(parents=True, exist_ok=True)
        self.run_dir = run_dir
        self._wandb = None
        if wandb_mode != "disabled":
            self._wandb = _start_wandb(run_dir, wandb_mode, project, config or {})

    @property
    def wandb_id(self) -> str | None:
        return None if self._wandb is None else self._wandb.id

    def message(self, text: str) -> None:
        print(text, flush=True)
        with (self.run_dir / "train.log").open("a", encoding="utf-8") as handle:
            handle.write(f"{text}\n")

    def log(self, kind: str, update: int, values: dict[str, float]) -> None:
        # Appended, so after a resume the last record of a (kind, update) pair is the valid one.
        record = {"kind": kind, "update": update, **values}
        with (self.run_dir / "metrics.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(f"{json.dumps(record)}\n")
        shown = "  ".join(f"{key}={_format(value)}" for key, value in values.items())
        self.message(f"{kind:<6} update {update:>7}  {shown}")
        if self._wandb is not None:
            self._wandb.log({f"{kind}/{key}": value for key, value in values.items()}, step=update)

    def close(self) -> None:
        if self._wandb is not None:
            self._wandb.finish()


def record_session(run_dir: Path, run: dict[str, Any], session: dict[str, Any]) -> None:
    """Add one launch to ``run.json``; ``run`` holds what stays fixed across launches."""
    path = run_dir / "run.json"
    previous = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    sessions = [*previous.get("sessions", []), session]
    write_json(path, {**run, "sessions": sessions})


def _format(value: float) -> str:
    if isinstance(value, int):
        return str(value)
    return f"{value:.4g}" if abs(value) >= 1000 or 0 < abs(value) < 0.001 else f"{value:.4f}"


def _start_wandb(run_dir: Path, mode: str, project: str, config: dict[str, Any]) -> Any:
    # W&B otherwise writes caches and settings into the home directory.
    for name, folder in (("CACHE", "cache"), ("CONFIG", "config"), ("DATA", "data")):
        os.environ.setdefault(f"WANDB_{name}_DIR", str(run_dir.resolve() / "wandb" / folder))
    os.environ.setdefault("WANDB_SILENT", "true")
    os.environ.setdefault("WANDB_ERROR_REPORTING", "false")
    import wandb

    return wandb.init(
        project=project, mode=mode, dir=str(run_dir), name=run_dir.name, config=config
    )
