import csv
import json
from pathlib import Path

import pytest

from nmt.study import StudyConfig
from nmt.study_report import (
    aggregate,
    collect_runs,
    markdown_report,
    write_csv,
    write_figures,
)
from study_results import SIZES, result


def config(tmp_path: Path, seeds: list[int] | None = None, name: str = "ablation") -> StudyConfig:
    return StudyConfig(
        name=name,
        train_config="unused.yaml",
        tokenizers=[f"data/{kind}_{size}.model" for kind in ("bpe", "unigram") for size in SIZES],
        dropouts=[0.3],
        seeds=seeds or [1],
        updates=100,
        results_dir=str(tmp_path),
    )


@pytest.fixture
def study(tmp_path: Path) -> list[StudyConfig]:
    scores = {("bpe", 8000): 40, ("bpe", 16000): 44, ("bpe", 32000): 42}
    scores |= {("unigram", 8000): 41, ("unigram", 16000): 43, ("unigram", 32000): 41.5}
    for (kind, size), chrf in scores.items():
        result(tmp_path, kind, size, chrf)
    result(tmp_path, "bpe", 16000, 46, seed=2)
    return [config(tmp_path), config(tmp_path, seeds=[2, 3], name="seeds")]


def test_runs_of_several_studies_are_collected_once(study: list[StudyConfig]) -> None:
    runs, missing = collect_runs(study)

    assert len(runs) == 7
    assert "bpe_16000-d0.3-s2" in {run["name"] for run in runs}
    # Seed 3 of every configuration and seed 2 of five of them have no results.
    assert len(missing) == 11


def test_seeds_are_aggregated_with_the_sample_standard_deviation(
    study: list[StudyConfig],
) -> None:
    rows = {row["tokenizer_name"]: row for row in aggregate(collect_runs(study)[0])}

    replicated = rows["bpe_16000"]
    assert replicated["seeds"] == 2
    assert replicated["valid_chrf_mean"] == pytest.approx(45)
    assert replicated["valid_chrf_std"] == pytest.approx(2**0.5)
    assert replicated["test_chrf_mean"] == pytest.approx(44)
    single = rows["unigram_8000"]
    assert single["seeds"] == 1 and single["valid_chrf_std"] is None


def test_the_table_names_the_best_configuration_on_validation(
    study: list[StudyConfig],
) -> None:
    runs, missing = collect_runs(study[:1])

    text = markdown_report(runs, missing)

    assert "**bpe_16000**" in text
    assert "44.00" in text and "1.00" in text  # 1.00 ahead of unigram_16000
    assert text.count("| bpe_") + text.count("| unigram_") >= 6
    assert "35.0" in text and "1.50" in text  # parameters in millions, training hours
    assert "tok:13a" in text and "nw:2" in text
    assert "No results" not in text


def test_missing_runs_are_listed(tmp_path: Path) -> None:
    result(tmp_path, "bpe", 8000, 40)

    runs, missing = collect_runs([config(tmp_path)])

    assert len(runs) == 1 and len(missing) == 5
    assert "No results: `bpe_16000-d0.3-s1`" in markdown_report(runs, missing)


def test_csv_holds_one_row_per_run(tmp_path: Path, study: list[StudyConfig]) -> None:
    runs, _ = collect_runs(study)

    write_csv(tmp_path / "table.csv", runs)

    with (tmp_path / "table.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 7
    best = next(row for row in rows if row["name"] == "bpe_16000-d0.3-s1")
    assert float(best["valid_chrf"]) == 44 and float(best["test_bleu"]) == 18
    assert float(best["epochs"]) == 2.5 and best["updates"] == "100"
    assert next(r for r in rows if r["seed"] == "2")["restarts"] == "1"


def test_the_table_shows_results_on_the_first_grid(tmp_path: Path) -> None:
    content = result(tmp_path, "bpe", 8000, 40)
    first = {
        "selection": {"length_penalty": 2.0},
        "valid": content["valid"],
        "test": content["test"],
    }
    content["original_grid"] = first
    content["selection"]["length_penalty"] = 3.2
    (tmp_path / f"{content['name']}.json").write_text(json.dumps(content))
    result(tmp_path, "bpe", 16000, 41)
    runs, missing = collect_runs([config(tmp_path)])

    write_csv(tmp_path / "table.csv", runs)
    text = markdown_report(runs, missing)

    with (tmp_path / "table.csv").open() as handle:
        rows = {row["tokenizer_name"]: row for row in csv.DictReader(handle)}
    assert rows["bpe_8000"]["first_grid_length_penalty"] == "2.0"
    assert float(rows["bpe_8000"]["first_grid_test_chrf"]) == 39
    assert rows["bpe_16000"]["first_grid_length_penalty"] == ""
    assert "First grid" in text and "3.2" in text


def test_figures_are_drawn_from_the_results(tmp_path: Path, study: list[StudyConfig]) -> None:
    runs, _ = collect_runs(study)

    paths = write_figures(tmp_path / "figures", runs)

    assert sorted(path.name for path in paths) == [
        "ablation_chrf_by_vocabulary.png",
        "ablation_learning_curves.png",
    ]
    for path in paths:
        assert path.read_bytes().startswith(b"\x89PNG") and path.stat().st_size > 10_000
