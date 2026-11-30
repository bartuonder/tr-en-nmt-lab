"""A study: several training runs that differ only in tokenizer, dropout or seed.

Runs are trained and evaluated one after another under a watchdog. Finished work is kept, so
launching a study again continues it, and studies sharing a runs directory share their runs.
"""

import contextlib
import itertools
import sys
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from nmt.config import load_config
from nmt.files import write_json
from nmt.provenance import git_commit
from nmt.report import latest_records, read_records
from nmt.study_eval import EvaluationPlan
from nmt.watchdog import WatchdogConfig, read_restarts, run_supervised


@dataclass
class Variant:
    """Training settings shared by a group of runs, such as a model size or another data set."""

    name: str
    # key=value settings of the training config.
    overrides: list[str] = field(default_factory=list)


@dataclass
class StudyConfig:
    name: str
    train_config: str
    tokenizers: list[str]
    dropouts: list[float]
    seeds: list[int]
    updates: int
    runs_dir: str = "runs/study"
    results_dir: str = "results/runs"
    evaluation: EvaluationPlan = field(default_factory=EvaluationPlan)
    watchdog: WatchdogConfig = field(default_factory=WatchdogConfig)
    # Optional further dimension; the variant name starts the run name.
    variants: list[Variant] = field(default_factory=list)


@dataclass(frozen=True)
class Run:
    name: str
    tokenizer: str
    dropout: float
    seed: int
    overrides: tuple[str, ...] = ()


def plan_runs(config: StudyConfig) -> list[Run]:
    runs = []
    for variant, tokenizer, dropout, seed in itertools.product(
        config.variants or [None], config.tokenizers, config.dropouts, config.seeds
    ):
        name = f"{Path(tokenizer).stem}-d{dropout}-s{seed}"
        overrides: tuple[str, ...] = ()
        if variant is not None:
            name, overrides = f"{variant.name}-{name}", tuple(variant.overrides)
        runs.append(Run(name, tokenizer, dropout, seed, overrides))
    return runs


def run_study(config_path: Path, overrides: list[str] | None = None) -> dict[str, Any]:
    """Train and evaluate every unfinished run and return the status of all of them."""
    overrides = overrides or []
    config = load_config(StudyConfig, config_path, overrides)
    report: dict[str, Any] = {"study": config.name, "git_commit": git_commit(), "runs": []}
    status_path = Path(config.results_dir) / "status" / f"{config.name}.json"
    runs = plan_runs(config)
    for number, run in enumerate(runs, start=1):
        _say(f"[{number}/{len(runs)}] {run.name}")
        report["runs"].append(_run_one(config, config_path, overrides, run))
        # Written after every run, so a study that is interrupted still shows where it was.
        write_json(status_path, report)
    return report


def _run_one(
    config: StudyConfig, config_path: Path, overrides: list[str], run: Run
) -> dict[str, Any]:
    run_dir = Path(config.runs_dir) / run.name
    results = Path(config.results_dir) / f"{run.name}.json"
    failure = run_dir / "failed.yaml"
    if failure.exists():
        stage = yaml.safe_load(failure.read_text(encoding="utf-8"))["stage"]
        _say(f"  failed earlier during {stage}; remove {failure} to try again")
        return _status(run, run_dir, "failed", stage)

    if not _trained(run_dir, config.updates):
        _say(f"  training to {config.updates} updates ({run_dir / 'console.log'})")
        settings = {
            "run_dir": run_dir,
            "tokenizer": run.tokenizer,
            "model.dropout": run.dropout,
            "seed": run.seed,
            "updates": config.updates,
        }
        command = [sys.executable, "-m", "nmt.train", "--config", config.train_config, "--set"]
        # The study's own settings come last, so a variant cannot override them.
        command += [*run.overrides, *(f"{key}={value}" for key, value in settings.items())]
        finished = run_supervised(
            command,
            console=run_dir / "console.log",
            watched=[run_dir / "train.log", run_dir / "metrics.jsonl"],
            restart_log=run_dir / "restarts.jsonl",
            config=config.watchdog,
            progress=lambda: _last_update(run_dir),
        )
        if not finished:
            return _fail(run, run_dir, "training")

    if not _evaluated(results, config):
        _say(f"  evaluating ({run_dir / 'eval.log'})")
        command = [sys.executable, "-m", "nmt.study_eval", "--config", str(config_path)]
        command += ["--run", run.name]
        if overrides:
            command += ["--set", *overrides]
        finished = run_supervised(
            command,
            console=run_dir / "eval.log",
            watched=[run_dir / "eval.log"],
            restart_log=run_dir / "eval_restarts.jsonl",
            config=config.watchdog,
        )
        if not finished:
            return _fail(run, run_dir, "evaluation")
    _say("  finished")
    return _status(run, run_dir, "finished", None)


def _trained(run_dir: Path, updates: int) -> bool:
    summary = run_dir / "summary.json"
    if not summary.exists():
        return False
    # JSON is a subset of YAML.
    return yaml.safe_load(summary.read_text(encoding="utf-8"))["update"] >= updates


def _evaluated(results: Path, config: StudyConfig) -> bool:
    if not results.exists():
        return False
    stored = yaml.safe_load(results.read_text(encoding="utf-8"))
    has_test = stored["test"] is not None
    measured = {row["length_penalty"] for row in stored["selection"]["grid"]}
    return (
        stored["updates"] >= config.updates
        and (has_test or not config.evaluation.test)
        and measured.issuperset(config.evaluation.length_penalties)
    )


def _last_update(run_dir: Path) -> int | None:
    with contextlib.suppress(FileNotFoundError):
        records = latest_records(read_records(run_dir), "train")
        return records[-1]["update"] if records else None
    return None


def _fail(run: Run, run_dir: Path, stage: str) -> dict[str, Any]:
    run_dir.mkdir(parents=True, exist_ok=True)
    note = {"stage": stage, "time": datetime.now(UTC).isoformat(timespec="seconds")}
    (run_dir / "failed.yaml").write_text(yaml.safe_dump(note), encoding="utf-8")
    _say(f"  FAILED during {stage}; continuing with the next run")
    return _status(run, run_dir, "failed", stage)


def _status(run: Run, run_dir: Path, status: str, stage: str | None) -> dict[str, Any]:
    log = "eval_restarts.jsonl" if stage == "evaluation" else "restarts.jsonl"
    restarts = [e for e in read_restarts(run_dir / log) if e["action"] == "restart"]
    return {"name": run.name, "status": status, "stage": stage, "restarts": len(restarts)}


def _say(text: str) -> None:
    print(f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  {text}", flush=True)
