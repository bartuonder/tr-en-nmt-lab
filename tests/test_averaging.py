from collections.abc import Callable
from pathlib import Path

import pytest
import torch

from nmt import averaging
from nmt.averaging import average_run, choose_count, snapshot_paths
from nmt.checkpoint import load_checkpoint
from nmt.evaluate import translate
from nmt.files import read_lines, sha256_file
from nmt.study_eval import EvaluationPlan
from nmt.train import TrainConfig, ValidationConfig, train


@pytest.fixture(scope="module")
def directory(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return tmp_path_factory.mktemp("averaging")


@pytest.fixture
def run_dir(directory: Path, toy_config: Callable[..., TrainConfig]) -> Path:
    run = directory / "run"
    if not (run / "summary.json").exists():
        validation = ValidationConfig(every=3, bleu_sentences=10, max_length=12)
        train(toy_config(run, updates=8, snapshot_every=2, validation=validation))
    return run


@pytest.fixture
def plan(toy_data: Path) -> EvaluationPlan:
    return EvaluationPlan(
        valid_source=str(toy_data / "valid.tr"),
        valid_reference=str(toy_data / "valid.en"),
        test_source=str(toy_data / "valid.tr"),
        test_reference=str(toy_data / "valid.en"),
        length_penalties=[0.6, 1.4],
        max_length=12,
        device="cpu",
    )


def test_the_last_checkpoints_are_taken_in_order(run_dir: Path) -> None:
    paths = snapshot_paths(run_dir, 3, last=8, spacing=2)

    assert [path.name for path in paths] == [f"update_{u:08d}.pt" for u in (4, 6, 8)]


@pytest.mark.parametrize(("count", "last"), [(5, 8), (1, 10)])
def test_a_missing_checkpoint_is_an_error(run_dir: Path, count: int, last: int) -> None:
    with pytest.raises(ValueError, match="lacks"):
        snapshot_paths(run_dir, count, last=last, spacing=2)


@pytest.mark.parametrize(
    ("scores", "expected"),
    [({3: 1.0, 5: 2.0, 10: 1.5}, 5), ({10: 2.0, 3: 2.0, 5: 1.0}, 3), ({5: 0.0}, 5)],
)
def test_the_best_count_wins_and_ties_go_to_the_smaller(scores: dict, expected: int) -> None:
    assert choose_count(scores) == expected


def test_only_the_final_and_the_chosen_average_translate_the_test_set(
    run_dir: Path, plan: EvaluationPlan, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    translated = []

    def counting(model, tokenizer, lines, decode, *args):
        translated.append(len(lines))
        return translate(model, tokenizer, lines, decode, *args)

    monkeypatch.setattr(averaging, "translate", counting)

    result = average_run(run_dir, plan, [2, 3], tmp_path)

    sources = read_lines(Path(plan.test_source))
    assert translated == [len(sources)] * 2
    systems = {system["name"]: system for system in result["systems"]}
    assert list(systems) == ["final", "average-2", "average-3"]
    chosen = f"average-{result['chosen_count']}"
    assert {name for name, s in systems.items() if s["test"]} == {"final", chosen}
    scores = {c: systems[f"average-{c}"]["valid"]["metrics"]["chrf"]["score"] for c in (2, 3)}
    assert result["chosen_count"] == choose_count(scores)
    assert result["comparisons"]["test"]["a"] == "final"
    assert result["comparisons"]["test"]["b"] == chosen
    for system in systems.values():
        assert sha256_file(Path(system["checkpoint"]["path"])) == system["checkpoint"]["sha256"]
        assert system["selection"]["length_penalty"] in (0.6, 1.4)


def test_the_average_is_the_mean_of_its_checkpoints(
    run_dir: Path, plan: EvaluationPlan, tmp_path: Path
) -> None:
    average_run(run_dir, plan, [2], tmp_path)

    first, second = (load_checkpoint(p)["model"] for p in snapshot_paths(run_dir, 2, 8, 2))
    average = load_checkpoint(tmp_path / "average-2.pt")["model"]
    for name, value in average.items():
        torch.testing.assert_close(value, (first[name] + second[name]) / 2)


def test_a_run_without_periodic_checkpoints_is_refused(
    plan: EvaluationPlan, tmp_path: Path, toy_config: Callable[..., TrainConfig]
) -> None:
    train(toy_config(tmp_path / "plain", updates=2))

    with pytest.raises(ValueError, match="without periodic"):
        average_run(tmp_path / "plain", plan, [2], tmp_path / "work")
