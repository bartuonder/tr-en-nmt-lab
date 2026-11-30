import json
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path

import pytest
import yaml

from nmt import study_eval
from nmt.files import read_lines, sha256_file
from nmt.study import StudyConfig, run_study
from nmt.study_eval import EvaluationPlan, evaluate_run
from nmt.train import TrainConfig, ValidationConfig
from nmt.watchdog import WatchdogConfig

RUN = "bpe_64-d0.2-s1"


@pytest.fixture
def trained(
    tmp_path: Path, toy_data: Path, toy_config: Callable[..., TrainConfig]
) -> tuple[Path, StudyConfig, Path]:
    """A finished run of a tiny study, evaluated on a grid with one length penalty."""
    validation = ValidationConfig(every=3, bleu_sentences=10, max_length=12)
    base = toy_config(tmp_path / "unused", validation=validation)
    (tmp_path / "train.yaml").write_text(yaml.safe_dump(asdict(base)))
    plan = EvaluationPlan(
        valid_source=str(toy_data / "valid.tr"),
        valid_reference=str(toy_data / "valid.en"),
        test_source=str(toy_data / "valid.tr"),
        test_reference=str(toy_data / "valid.en"),
        length_penalties=[1.0],
        max_length=12,
        device="cpu",
    )
    study = StudyConfig(
        name="s",
        train_config=str(tmp_path / "train.yaml"),
        tokenizers=[str(toy_data / "bpe_64.model")],
        dropouts=[0.2],
        seeds=[1],
        updates=6,
        runs_dir=str(tmp_path / "runs"),
        results_dir=str(tmp_path / "results"),
        evaluation=plan,
        watchdog=WatchdogConfig(stall_minutes=2, max_restarts=0, poll_seconds=0.2),
    )
    path = tmp_path / "study.yaml"
    path.write_text(yaml.safe_dump(asdict(study)))
    assert run_study(path)["runs"][0]["status"] == "finished"
    return tmp_path / "runs" / RUN, study, tmp_path / "results" / f"{RUN}.json"


def scripted(monkeypatch: pytest.MonkeyPatch, reference: Path, perfect_at: float) -> list[float]:
    """Make translation return the references at one penalty and nonsense at the others."""
    calls: list[float] = []

    def translate(model, tokenizer, lines, decode, max_tokens=4000):
        calls.append(decode.length_penalty)
        if decode.length_penalty == perfect_at:
            return read_lines(reference)
        # Empty output scores zero, below anything the model itself produces.
        return [""] * len(lines)

    monkeypatch.setattr(study_eval, "translate", translate)
    return calls


def extended(plan: EvaluationPlan, *penalties: float) -> EvaluationPlan:
    return EvaluationPlan(**asdict(plan) | {"length_penalties": [1.0, *penalties]})


def test_a_better_new_penalty_replaces_the_choice_and_keeps_the_old_result(
    trained: tuple, toy_data: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_dir, study, path = trained
    first = json.loads(path.read_text())
    calls = scripted(monkeypatch, toy_data / "valid.en", perfect_at=3.0)

    result = evaluate_run(run_dir, extended(study.evaluation, 3.0, 5.0), path)

    # Only the new penalties are translated on validation, then the test set once.
    assert calls == [3.0, 5.0, 3.0]
    assert [row["length_penalty"] for row in result["selection"]["grid"]] == [1.0, 3.0, 5.0]
    assert result["selection"]["grid"][0] == first["selection"]["grid"][0]
    assert result["selection"]["length_penalty"] == 3.0
    assert result["selection"]["at_grid_edge"] is False
    assert result["valid"]["metrics"]["chrf"]["score"] == pytest.approx(100)
    assert result["test"]["metrics"]["chrf"]["score"] == pytest.approx(100)
    original = result["original_grid"]
    for key in ("selection", "valid", "test", "evaluation_commit"):
        assert original[key] == first[key]
    # The old outputs are still there, unchanged.
    for split in ("valid", "test"):
        old = original[split]
        assert old["hypotheses"] != result[split]["hypotheses"]
        assert sha256_file(Path(old["hypotheses"])) == old["hypotheses_sha256"]
        assert sha256_file(Path(result[split]["hypotheses"])) == result[split]["hypotheses_sha256"]


def test_an_unchanged_choice_leaves_the_test_set_alone(
    trained: tuple, toy_data: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_dir, study, path = trained
    first = json.loads(path.read_text())
    # Empty output at every new penalty: the old choice stays.
    calls = scripted(monkeypatch, toy_data / "valid.en", perfect_at=-1)
    assert first["valid"]["metrics"]["chrf"]["score"] > 0

    result = evaluate_run(run_dir, extended(study.evaluation, 3.0), path)

    assert calls == [3.0]
    assert result["selection"]["length_penalty"] == 1.0
    assert result["selection"]["at_grid_edge"] is True
    assert result["valid"] == first["valid"] and result["test"] == first["test"]
    assert result["original_grid"]["selection"] == first["selection"]


def test_a_second_extension_keeps_the_first_original(
    trained: tuple, toy_data: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_dir, study, path = trained
    first = json.loads(path.read_text())
    scripted(monkeypatch, toy_data / "valid.en", perfect_at=3.0)
    evaluate_run(run_dir, extended(study.evaluation, 3.0), path)

    result = evaluate_run(run_dir, extended(study.evaluation, 3.0, 5.0), path)

    assert result["original_grid"]["selection"] == first["selection"]
    assert result["selection"]["length_penalty"] == 3.0


def test_nothing_is_translated_when_the_grid_has_not_grown(
    trained: tuple, toy_data: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_dir, study, path = trained
    first = json.loads(path.read_text())
    calls = scripted(monkeypatch, toy_data / "valid.en", perfect_at=1.0)

    result = evaluate_run(run_dir, study.evaluation, path)

    assert calls == []
    assert result["selection"] == first["selection"]
    assert "original_grid" not in result


def test_a_study_evaluates_again_when_its_grid_grows(trained: tuple, tmp_path: Path) -> None:
    run_dir, study, path = trained
    study.evaluation = extended(study.evaluation, 2.0)
    config = tmp_path / "extended.yaml"
    config.write_text(yaml.safe_dump(asdict(study)))
    log = (run_dir / "eval.log").read_text()

    run_study(config)

    assert len((run_dir / "eval.log").read_text()) > len(log)
    stored = json.loads(path.read_text())
    assert [row["length_penalty"] for row in stored["selection"]["grid"]] == [1.0, 2.0]
    log = (run_dir / "eval.log").read_text()
    run_study(config)
    assert (run_dir / "eval.log").read_text() == log
    assert len(json.loads((run_dir / "run.json").read_text())["sessions"]) == 1
