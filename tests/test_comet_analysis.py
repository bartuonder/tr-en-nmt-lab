import csv
from pathlib import Path

import numpy as np
import pytest

from nmt.comet_analysis import (
    agreement,
    analyse,
    disagreements,
    distillation_effects,
    load_scores,
    system_rows,
)
from nmt.files import sha256_file, write_json, write_lines
from nmt.stats import paired_bootstrap_means


def test_equal_scores_show_no_difference() -> None:
    scores = [0.1, 0.5, 0.9] * 20

    assert paired_bootstrap_means(scores, scores) == 1.0


def test_a_consistent_gain_is_detected_and_noise_is_not() -> None:
    rng = np.random.default_rng(0)
    base = rng.uniform(0, 1, 500)
    better = list(base + 0.05)
    # Large differences in both directions around a tiny mean gain.
    noisy = list(base + np.tile([0.3, -0.3], 250) + 0.001)

    assert paired_bootstrap_means(list(base), better) == pytest.approx(1 / 1001)
    assert paired_bootstrap_means(list(base), noisy) > 0.05
    assert paired_bootstrap_means(better, list(base)) == pytest.approx(1 / 1001)


def test_unpaired_scores_are_refused() -> None:
    with pytest.raises(ValueError, match="one length"):
        paired_bootstrap_means([1.0], [1.0, 2.0])


def row(name: str, comet: float, chrf: float, bleu: float) -> dict:
    return {"system": name, "comet": comet, "chrf": chrf, "bleu": bleu}


def test_pairs_ordered_differently_are_listed() -> None:
    rows = [row("a", 0.9, 50, 20), row("b", 0.8, 40, 25), row("c", 0.1, 30, 10)]

    assert disagreements(rows, "comet", "chrf") == []
    assert disagreements(rows, "comet", "bleu") == [["a", "b"]]
    found = {(e["first"], e["second"]): e for e in agreement(rows)}
    assert found["comet", "chrf"]["spearman"] == pytest.approx(1)
    assert found["chrf", "bleu"]["pairs"] == 3


def results_entry(directory: Path, name: str, chrf: float) -> dict:
    path = directory / f"{name}.hyp"
    write_lines(path, [name] * 4)
    metrics = {"chrf": {"score": chrf}, "bleu": {"score": chrf / 2}}
    return {
        "name": name,
        "test": {
            "hypotheses": str(path),
            "hypotheses_sha256": sha256_file(path),
            "metrics": metrics,
        },
    }


@pytest.fixture
def results(tmp_path: Path) -> Path:
    """Results of a teacher, one distilled student and its control, with their COMET scores."""
    names = {"teacher": ("runs", 44.0, 0.7), "kd": ("students", 42.0, 0.6)}
    names["real"] = ("students", 41.0, 0.4)
    segments = {
        name: [value, value + 0.1, value, value + 0.1] for name, (*_, value) in names.items()
    }
    table = tmp_path / "comet" / "segments.csv"
    table.parent.mkdir()
    with table.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(segments)
        writer.writerows(zip(*segments.values(), strict=True))
    entries = []
    for name, (folder, chrf, value) in names.items():
        entry = results_entry(tmp_path, name, chrf)
        write_json(tmp_path / folder / f"{name}.json", entry)
        entries.append(
            {
                "system": name,
                "hypotheses_sha256": entry["test"]["hypotheses_sha256"],
                "sentences": 4,
                "score": value + 0.05,
            }
        )
    (tmp_path / "references").mkdir()
    record = {"segments": str(table), "segments_sha256": sha256_file(table), "systems": entries}
    write_json(tmp_path / "comet" / "scores.json", record)
    effect = {"student": "6x2-d512", "chrf_delta": 1.0, "chrf_p": 0.01}
    effect |= {"bleu_delta": 0.5, "bleu_p": 0.2}
    systems = [
        {"system": "teacher", "layers": "6+6", "d_model": 512, "data": "real"},
        {"system": "kd", "layers": "6+2", "d_model": 512, "data": "distilled"},
        {"system": "real", "layers": "6+2", "d_model": 512, "data": "real"},
    ]
    write_json(
        tmp_path / "m6" / "summary.json",
        {"systems": systems, "distilled_against_real": [effect]},
    )
    return tmp_path


def test_the_analysis_ranks_systems_and_adds_comet_to_distillation(results: Path) -> None:
    found = analyse(results)

    ranks = {r["system"]: r["comet_rank"] for r in found["systems"]}
    assert ranks == {"teacher": 1, "kd": 2, "real": 3}
    (effect,) = found["distilled_against_real"]
    assert effect["comet_delta"] == pytest.approx(0.2) and effect["comet_p"] < 0.01
    assert effect["chrf_delta"] == 1.0 and found["post_hoc"] is True


def test_changed_segment_scores_are_refused(results: Path) -> None:
    table = results / "comet" / "segments.csv"
    table.write_text(table.read_text().replace("0.7", "0.9", 1))

    with pytest.raises(ValueError, match="recorded with"):
        load_scores(results)


def test_scores_of_another_output_are_refused(results: Path) -> None:
    record, _ = load_scores(results)
    other = results_entry(results, "teacher", 1.0)
    other["test"]["hypotheses_sha256"] = "0" * 64

    with pytest.raises(ValueError, match="another output"):
        system_rows(record | {"systems": record["systems"][:1]}, [other])


def test_distillation_pairs_are_matched_by_size() -> None:
    effects = [{"student": "3x3-d256", "chrf_delta": 0, "chrf_p": 1, "bleu_delta": 0, "bleu_p": 1}]
    students = [
        {"system": "a", "layers": "3+3", "d_model": 256, "data": "distilled"},
        {"system": "b", "layers": "3+3", "d_model": 256, "data": "real"},
    ]

    (found,) = distillation_effects(effects, students, {"a": [0.2, 0.2], "b": [0.5, 0.5]})

    assert found["comet_delta"] == pytest.approx(-0.3)
