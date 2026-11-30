"""Compare distilled students with their real-data controls and with the teacher."""

import csv
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from nmt.analysis import compare
from nmt.files import atomic_path

Run = dict[str, Any]

PREFIXES = {"kd-": "distilled", "real-": "real"}


def summarize_students(teacher: Run, students: Sequence[Run]) -> dict[str, Any]:
    """Pair every distilled student with the control of the same size.

    Students are named ``kd-<size>-...`` or ``real-<size>-...``.
    """
    if any(run["tokenizer_sha256"] != teacher["tokenizer_sha256"] for run in students):
        raise ValueError("every student must use the teacher's tokenizer")
    by_size: dict[str, dict[str, Run]] = {}
    for run in students:
        prefix = next(p for p in PREFIXES if run["name"].startswith(p))
        by_size.setdefault(_size(run), {})[PREFIXES[prefix]] = run
    systems = [_row(teacher, teacher, "real")]
    against_real, against_teacher = [], []
    for size, pair in by_size.items():
        for data in ("distilled", "real"):
            if data in pair:
                systems.append(_row(pair[data], teacher, data))
        if len(pair) == 2:
            result = compare(pair["real"], pair["distilled"], "test")
            against_real.append({"student": size, **result})
        if "distilled" in pair:
            result = compare(teacher, pair["distilled"], "test")
            against_teacher.append({"student": size, **result})
    return {
        "teacher": teacher["name"],
        "systems": systems,
        "distilled_against_real": against_real,
        "distilled_against_teacher": against_teacher,
    }


def markdown_students(summary: dict[str, Any]) -> str:
    lines = [
        "# Distillation",
        "",
        "Written by `scripts/distill_report.py` from the files in `results/`. The settings were",
        "fixed beforehand in `research_questions.md`. One seed per student.",
        "",
        "## Systems",
        "",
        "| System | Layers | Model size | Params (M) | Training data | Length penalty "
        "| Valid BLEU | Valid chrF++ | Test BLEU | Test chrF++ | Test chrF++ - teacher "
        "| Epochs | Train (h) |",
        "|---" * 13 + "|",
    ]
    for row in summary["systems"]:
        cells = [
            row["system"],
            row["layers"],
            str(row["d_model"]),
            f"{row['parameters'] / 1e6:.1f}",
            row["data"],
            f"{row['length_penalty']:g}",
            *(f"{row[key]:.2f}" for key in ("valid_bleu", "valid_chrf", "test_bleu", "test_chrf")),
            f"{row['test_chrf_minus_teacher']:+.2f}",
            f"{row['epochs']:.1f}",
            f"{row['train_hours']:.2f}",
        ]
        lines.append(f"| {' | '.join(cells)} |")
    sections = (
        ("Distilled against real data", "distilled_against_real", "distilled minus real"),
        (
            "Distilled students against the teacher",
            "distilled_against_teacher",
            "student minus teacher",
        ),
    )
    for title, key, direction in sections:
        lines += [
            "",
            f"## {title}",
            "",
            f"Paired bootstrap on the test set, {direction}.",
            "",
            "| Student | Δ chrF++ | p | Δ BLEU | p |",
            "|---" * 5 + "|",
        ]
        for row in summary[key]:
            lines.append(
                f"| {row['student']} | {row['chrf_delta']:+.2f} | {_p(row['chrf_p'])} "
                f"| {row['bleu_delta']:+.2f} | {_p(row['bleu_p'])} |"
            )
    return "\n".join(lines) + "\n"


def write_student_csv(path: Path, summary: dict[str, Any]) -> None:
    rows = summary["systems"]
    with (
        atomic_path(path) as temporary,
        temporary.open("w", encoding="utf-8", newline="") as handle,
    ):
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _size(run: Run) -> str:
    model = run["training"]["config"]["model"]
    return f"{model['encoder_layers']}x{model['decoder_layers']}-d{model['d_model']}"


def _row(run: Run, teacher: Run, data: str) -> dict[str, Any]:
    model = run["training"]["config"]["model"]
    metrics = {
        f"{split}_{metric}": run[split]["metrics"][metric]["score"]
        for split in ("valid", "test")
        for metric in ("bleu", "chrf")
    }
    return {
        "system": run["name"],
        "layers": f"{model['encoder_layers']}+{model['decoder_layers']}",
        "d_model": model["d_model"],
        "parameters": run["parameters"],
        "data": data,
        "length_penalty": run["selection"]["length_penalty"],
        **metrics,
        "test_chrf_minus_teacher": metrics["test_chrf"]
        - teacher["test"]["metrics"]["chrf"]["score"],
        "epochs": run["epochs"],
        "train_hours": run["training"]["train_seconds"] / 3600,
    }


def _p(value: float) -> str:
    return "<0.001" if value < 0.001 else f"{value:.3f}"
