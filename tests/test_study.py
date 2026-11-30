import json
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path

import pytest
import yaml

from nmt.files import read_lines, sha256_file
from nmt.study import StudyConfig, Variant, plan_runs, run_study
from nmt.study_eval import EvaluationPlan, choose_length_penalty, evaluate_run, tokenized_bleu
from nmt.train import TrainConfig, ValidationConfig
from nmt.watchdog import WatchdogConfig


def grid(*rows: tuple[float, float, float]) -> list[dict]:
    return [{"length_penalty": p, "bleu": bleu, "chrf": chrf} for p, bleu, chrf in rows]


def test_the_length_penalty_is_chosen_by_the_named_metric() -> None:
    rows = grid((0.6, 30, 50), (1.0, 32, 51), (1.4, 31, 53))

    assert choose_length_penalty(rows, "chrf") == 1.4
    assert choose_length_penalty(rows, "bleu") == 1.0


def test_a_tie_goes_to_the_smaller_penalty() -> None:
    assert choose_length_penalty(grid((1.2, 1, 50), (0.8, 1, 50), (1.0, 1, 40)), "chrf") == 0.8


def test_tokenized_bleu_ignores_how_punctuation_is_attached() -> None:
    references = ["it's a test, isn't it? the answer is yes."] * 3
    spaced = ["it's a test , isn't it ? the answer is yes ."] * 3

    result = tokenized_bleu(spaced, references)

    assert result["score"] == pytest.approx(100)
    assert "tok:none" in result["signature"]
    assert tokenized_bleu(["something else entirely here"] * 3, references)["score"] < 10


def test_runs_cover_every_combination() -> None:
    config = StudyConfig(
        name="s",
        train_config="t.yaml",
        tokenizers=["data/bpe_8000.model", "data/unigram_8000.model"],
        dropouts=[0.1, 0.3],
        seeds=[1, 2],
        updates=10,
    )

    names = [run.name for run in plan_runs(config)]

    assert len(names) == len(set(names)) == 8
    assert names[0] == "bpe_8000-d0.1-s1"
    assert names[-1] == "unigram_8000-d0.3-s2"


def test_variants_multiply_the_runs_and_prefix_their_names() -> None:
    config = StudyConfig(
        name="s",
        train_config="t.yaml",
        tokenizers=["data/unigram_8000.model"],
        dropouts=[0.1],
        seeds=[1],
        updates=10,
        variants=[Variant("small", ["model.d_model=256"]), Variant("real")],
    )

    runs = plan_runs(config)

    assert [run.name for run in runs] == [
        "small-unigram_8000-d0.1-s1",
        "real-unigram_8000-d0.1-s1",
    ]
    assert runs[0].overrides == ("model.d_model=256",) and runs[1].overrides == ()


def test_variant_settings_reach_the_trained_model(
    tmp_path: Path, study: Callable[..., Path]
) -> None:
    variants = [Variant("narrow", ["model.d_model=16", "model.ffn_dim=24"]), Variant("base")]

    report = run_study(study("variants", variants=variants, test=False))

    assert [run["status"] for run in report["runs"]] == ["finished", "finished"]
    narrow = load(tmp_path / "results" / "narrow-bpe_64-d0.2-s1.json")
    base = load(tmp_path / "results" / "base-bpe_64-d0.2-s1.json")
    assert narrow["training"]["config"]["model"]["d_model"] == 16
    assert narrow["parameters"] < base["parameters"]


@pytest.fixture
def study(
    tmp_path: Path, toy_data: Path, toy_config: Callable[..., TrainConfig]
) -> Callable[..., Path]:
    validation = ValidationConfig(every=3, bleu_sentences=10, max_length=12)
    base = toy_config(tmp_path / "unused", validation=validation)
    (tmp_path / "train.yaml").write_text(yaml.safe_dump(asdict(base)))

    def write(name: str, **changes: object) -> Path:
        plan = EvaluationPlan(
            valid_source=str(toy_data / "valid.tr"),
            valid_reference=str(toy_data / "valid.en"),
            test_source=str(toy_data / "valid.tr"),
            test_reference=str(toy_data / "valid.en"),
            length_penalties=[0.6, 1.0],
            max_length=12,
            device="cpu",
        )
        settings = {
            "name": name,
            "train_config": str(tmp_path / "train.yaml"),
            "tokenizers": [str(toy_data / "bpe_64.model")],
            "dropouts": [0.2],
            "seeds": [1],
            "updates": 6,
            "runs_dir": str(tmp_path / "runs"),
            "results_dir": str(tmp_path / "results"),
            "evaluation": plan,
            "watchdog": WatchdogConfig(stall_minutes=2, max_restarts=1, poll_seconds=0.2),
        }
        test = changes.pop("test", True)
        config = StudyConfig(**settings | changes)
        config.evaluation.test = test
        path = tmp_path / f"{name}.yaml"
        path.write_text(yaml.safe_dump(asdict(config)))
        return path

    return write


def load(path: Path) -> dict:
    return json.loads(path.read_text())


def test_a_study_trains_selects_on_validation_and_reuses_runs(
    tmp_path: Path, study: Callable[..., Path]
) -> None:
    selection = study("selection", dropouts=[0.0, 0.2], test=False)

    report = run_study(selection)

    assert [run["status"] for run in report["runs"]] == ["finished", "finished"]
    results = tmp_path / "results"
    first = load(results / "bpe_64-d0.2-s1.json")
    assert first["test"] is None
    assert (first["dropout"], first["seed"], first["updates"]) == (0.2, 1, 6)
    assert first["vocab_size"] == 64 and first["parameters"] > 0
    assert first["fertility_source"] >= 1
    assert first["epochs"] > 0
    rows = first["selection"]["grid"]
    assert [row["length_penalty"] for row in rows] == [0.6, 1.0]
    assert first["selection"]["length_penalty"] == choose_length_penalty(rows, "chrf")
    chosen = next(r for r in rows if r["length_penalty"] == first["selection"]["length_penalty"])
    assert first["valid"]["metrics"]["chrf"]["score"] == chosen["chrf"]
    hypotheses = Path(first["valid"]["hypotheses"])
    assert len(read_lines(hypotheses)) == 40
    assert first["valid"]["hypotheses_sha256"] == sha256_file(hypotheses)
    assert [record["update"] for record in first["curve"]["valid"]] == [3, 6]
    assert first["training"]["restarts"] == []
    assert first["training"]["sessions"][0]["git_commit"]
    status = load(tmp_path / "results" / "status" / "selection.json")
    assert status["runs"] == report["runs"]

    # The final study reuses the trained run and only adds the test set, once.
    final = study("final")
    run_study(final)

    second = load(results / "bpe_64-d0.2-s1.json")
    assert second["test"]["metrics"]["chrf"]["score"] >= 0
    assert second["selection"] == first["selection"]
    assert load(results / "bpe_64-d0.0-s1.json")["test"] is None
    run_dir = tmp_path / "runs" / "bpe_64-d0.2-s1"
    assert len(load(run_dir / "run.json")["sessions"]) == 1

    log = (run_dir / "eval.log").read_text()
    run_study(final)
    assert (run_dir / "eval.log").read_text() == log


def test_a_run_that_keeps_failing_is_reported_and_the_study_goes_on(
    tmp_path: Path, toy_data: Path, study: Callable[..., Path]
) -> None:
    broken = tmp_path / "missing_64.model"
    config = study("partial", tokenizers=[str(broken), str(toy_data / "bpe_64.model")])

    report = run_study(config)

    first, second = report["runs"]
    assert (first["status"], first["stage"], first["restarts"]) == ("failed", "training", 1)
    assert second["status"] == "finished"
    assert not (tmp_path / "results" / "missing_64-d0.2-s1.json").exists()

    # A failed run is not retried by launching the study again.
    again = run_study(config)
    assert again["runs"] == report["runs"]


def test_the_test_set_is_not_translated_again_for_another_checkpoint(
    tmp_path: Path, study: Callable[..., Path]
) -> None:
    run_study(study("first"))
    run_dir = tmp_path / "runs" / "bpe_64-d0.2-s1"
    result = tmp_path / "results" / "bpe_64-d0.2-s1.json"
    stored = load(result)
    stored["checkpoint"]["sha256"] = "0" * 64
    result.write_text(json.dumps(stored))
    plan = EvaluationPlan(**load_plan(tmp_path / "first.yaml"))

    with pytest.raises(ValueError, match="test set"):
        evaluate_run(run_dir, plan, result)


def load_plan(path: Path) -> dict:
    return yaml.safe_load(path.read_text())["evaluation"]
