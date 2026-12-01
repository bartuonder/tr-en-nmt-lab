import json
from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest

from nmt.analysis import sample_sentences
from nmt.error_analysis import sampled_lines, summarise
from nmt.files import sha256_file

ROOT = Path(__file__).parents[1]
LABELS = ROOT / "docs" / "error_annotations.json"


def run() -> dict[str, Any]:
    return {"name": "run", "valid": {"hypotheses_sha256": "abc", "sentences": 20}}


def labels() -> dict[str, Any]:
    first, second, third = sampled_lines(20, 3, seed=5)
    entries = [(first, "major", ["LEX", "FORM"]), (second, "minor", ["LEX"]), (third, "ok", [])]
    return {
        "run": "run",
        "split": "valid",
        "sampling_seed": 5,
        "hypotheses_sha256": "abc",
        "annotations": [
            {"line": line, "severity": severity, "categories": categories}
            for line, severity, categories in entries
        ],
    }


def test_severities_and_categories_are_counted() -> None:
    summary = summarise(labels(), run())

    assert summary["severity"] == {"major": 1, "minor": 1, "ok": 1}
    rows = {row["category"]: (row["sentences"], row["major"]) for row in summary["categories"]}
    assert rows["LEX"] == (2, 1) and rows["FORM"] == (1, 1) and rows["NAME"] == (0, 0)
    assert summary["categories"][0]["category"] == "LEX"


def test_the_sampled_lines_are_those_of_the_sampling_script(tmp_path: Path) -> None:
    scored = {}
    for key in ("source", "reference", "hypotheses"):
        path = tmp_path / key
        path.write_text("".join(f"{key} {n}\n" for n in range(20)), encoding="utf-8")
        scored |= {key: str(path), f"{key}_sha256": sha256_file(path)}

    drawn = sample_sentences({"valid": scored}, "valid", 6, 3)

    assert [sample["line"] for sample in drawn] == sampled_lines(20, 6, 3)


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        (lambda d: d.update(run="other"), "describe other, not run"),
        (lambda d: d.update(hypotheses_sha256="def"), "other outputs"),
        (lambda d: d.update(sampling_seed=6), "not the sample"),
        (lambda d: d["annotations"].pop(), "not the sample"),
        (lambda d: d["annotations"][0].update(severity="bad"), "severity"),
        (lambda d: d["annotations"][0].update(categories=["XYZ"]), "unknown categories"),
        (lambda d: d["annotations"][0].update(categories=["LEX", "LEX"]), "twice"),
        (lambda d: d["annotations"][0].update(categories=[]), "no category"),
        (lambda d: d["annotations"][2].update(categories=["LEX"]), "no category"),
    ],
)
def test_labels_that_do_not_fit_are_refused(change, reason: str) -> None:
    changed = deepcopy(labels())
    change(changed)

    with pytest.raises(ValueError, match=reason):
        summarise(changed, run())


def test_the_recorded_counts_are_those_of_the_tracked_labels() -> None:
    recorded = json.loads((ROOT / "results" / "error_analysis.json").read_text(encoding="utf-8"))
    tracked = json.loads(LABELS.read_text(encoding="utf-8"))
    teacher = json.loads((ROOT / "results" / "teacher.json").read_text(encoding="utf-8"))
    runs = ROOT / "results" / "runs" / f"{tracked['run']}.json"

    summary = summarise(tracked, json.loads(runs.read_text(encoding="utf-8")))

    assert tracked["run"] == teacher["teacher"] and tracked["split"] == "valid"
    assert recorded["labels_sha256"] == sha256_file(LABELS)
    assert {key: recorded[key] for key in summary} == summary
    assert all(entry["observation"] for entry in tracked["annotations"])
