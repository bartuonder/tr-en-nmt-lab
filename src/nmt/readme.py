"""The parts of README.md that are generated from results files.

Paths are relative to the repository root, so call these from there.
"""

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from nmt.config import load_config
from nmt.files import atomic_path
from nmt.study import StudyConfig
from nmt.study_report import collect_runs

NOT_RECORDED = "not recorded"


def replace_block(text: str, name: str, content: str) -> str:
    """Put ``content`` between the begin and end markers of the block ``name``."""
    begin, end = f"<!-- {name}:begin -->", f"<!-- {name}:end -->"
    head, found_begin, rest = text.partition(begin)
    _, found_end, tail = rest.partition(end)
    if not found_begin or not found_end:
        raise ValueError(f"markers of the block {name!r} not found")
    return f"{head}{begin}\n{content}\n{end}{tail}"


def table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    lines = [f"| {' | '.join(header)} |", "|---" * len(header) + "|"]
    return "\n".join(lines + [f"| {' | '.join(row)} |" for row in rows])


def study_runs(*names: str) -> list[dict[str, Any]]:
    studies = [load_config(StudyConfig, Path(f"configs/studies/{name}.yaml")) for name in names]
    runs, missing = collect_runs(studies)
    if missing:
        raise ValueError(f"runs without results: {', '.join(missing)}")
    return runs


def training_time(runs: Sequence[dict[str, Any]]) -> str:
    hours = sum(run["training"]["train_seconds"] for run in runs) / 3600
    plural = "run" if len(runs) == 1 else "runs"
    return f"{hours:.1f} h of training ({len(runs)} {plural}), plus evaluation"


def load_test_time(results: Sequence[dict[str, Any]]) -> str:
    seconds = sum(
        len(result["rows"]) * (result["warmup_seconds"] + result["measured_seconds"])
        for result in results
    )
    return f"over {seconds / 3600:.1f} h ({len(results)} server runs and the identity check)"


def durations() -> str:
    distill = json.loads(Path("results/m6/distill.json").read_text(encoding="utf-8"))
    students = study_runs("students")
    load = [
        json.loads(p.read_text("utf-8")) for p in sorted(Path("results/m8/load").glob("*.json"))
    ]
    minutes = distill["translation_seconds"] / 60
    rows = [
        ("`make data`", "network access", NOT_RECORDED),
        ("`make tokenizers`", "data", NOT_RECORDED),
        ("`make iwslt14`", "network access, GPU", training_time(study_runs("iwslt14"))),
        (
            "`make ablation`",
            "tokenizers, GPU",
            training_time(study_runs("dropout", "ablation", "seeds")),
        ),
        ("`make eval`", "study runs, network access, GPU", NOT_RECORDED),
        ("`make teacher`", "study runs, GPU", training_time(study_runs("teacher"))),
        (
            "`make distill`",
            "teacher, GPU",
            f"{minutes:.0f} min of translation, then {training_time(students)}",
        ),
        ("`make export`", "teacher and students", NOT_RECORDED),
        ("`make benchmark`", "exports, idle GPU", NOT_RECORDED),
        ("`make bundle`", "exports", NOT_RECORDED),
        ("`make serve`", "bundle, Docker with GPU", NOT_RECORDED),
        ("`make loadtest`", "both service images, idle GPU", load_test_time(load)),
        ("`make report`", "all results", NOT_RECORDED),
    ]
    return table(["Step, in this order", "Needs", "Time"], rows)


def readme_blocks() -> dict[str, str]:
    return {"durations": durations()}


def update_readme(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    for name, content in readme_blocks().items():
        text = replace_block(text, name, content)
    with atomic_path(path) as temporary:
        temporary.write_text(text, encoding="utf-8")
