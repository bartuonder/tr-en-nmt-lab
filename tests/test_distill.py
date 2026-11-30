import json
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path

import pytest
import yaml

from nmt import distill
from nmt.checkpoint import load_model
from nmt.decode import DecodeConfig
from nmt.distill import DistillConfig, distill_training_set, output_statistics
from nmt.evaluate import translate
from nmt.files import read_lines, sha256_file, write_json, write_lines
from nmt.study import StudyConfig, run_study
from nmt.study_eval import EvaluationPlan
from nmt.tokenizer import Tokenizer
from nmt.train import TrainConfig, ValidationConfig
from nmt.watchdog import WatchdogConfig

TEACHER = "bpe_64-d0.2-s1"


@pytest.fixture(scope="module")
def teacher_study(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return tmp_path_factory.mktemp("teacher")


@pytest.fixture
def config(
    teacher_study: Path, toy_data: Path, toy_config: Callable[..., TrainConfig], tmp_path: Path
) -> DistillConfig:
    """A tiny evaluated teacher, and a distillation of the toy validation sources with it."""
    results = teacher_study / "results"
    if not (results / f"{TEACHER}.json").exists():
        validation = ValidationConfig(every=3, bleu_sentences=10, max_length=12)
        base = toy_config(teacher_study / "unused", validation=validation)
        (teacher_study / "train.yaml").write_text(yaml.safe_dump(asdict(base)))
        plan = EvaluationPlan(
            valid_source=str(toy_data / "valid.tr"),
            valid_reference=str(toy_data / "valid.en"),
            test=False,
            length_penalties=[1.4],
            beam_size=2,
            max_length=12,
            device="cpu",
        )
        study = StudyConfig(
            name="t",
            train_config=str(teacher_study / "train.yaml"),
            tokenizers=[str(toy_data / "bpe_64.model")],
            dropouts=[0.2],
            seeds=[1],
            updates=6,
            runs_dir=str(teacher_study / "runs"),
            results_dir=str(results),
            evaluation=plan,
            watchdog=WatchdogConfig(stall_minutes=2, max_restarts=0, poll_seconds=0.2),
        )
        path = teacher_study / "study.yaml"
        path.write_text(yaml.safe_dump(asdict(study)))
        assert run_study(path)["runs"][0]["status"] == "finished"
        write_json(teacher_study / "teacher.json", {"teacher": TEACHER})
    return DistillConfig(
        teacher=str(teacher_study / "teacher.json"),
        results_dir=str(results),
        source=str(toy_data / "valid.tr"),
        targets=str(toy_data / "valid.en"),
        output_dir=str(tmp_path / "distilled"),
        stats_path=str(tmp_path / "stats.json"),
        shard_size=15,
        device="cpu",
    )


def counting(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    sizes: list[int] = []

    def wrapped(model, tokenizer, lines, decode, *args, **kwargs):
        sizes.append(len(lines))
        return translate(model, tokenizer, lines, decode, *args, **kwargs)

    monkeypatch.setattr(distill, "translate", wrapped)
    return sizes


def test_the_distilled_set_holds_the_teacher_translations(
    config: DistillConfig, toy_data: Path, teacher_study: Path
) -> None:
    stats = distill_training_set(config)

    sources = read_lines(toy_data / "valid.tr")
    output = Path(config.output_dir)
    assert read_lines(output / "train.tr") == sources
    teacher = json.loads((teacher_study / "results" / f"{TEACHER}.json").read_text())
    model, _ = load_model(Path(teacher["checkpoint"]["path"]))
    tokenizer = Tokenizer(toy_data / "bpe_64.model")
    decode = DecodeConfig(beam_size=2, length_penalty=1.4, max_length=12)
    assert read_lines(output / "train.en") == translate(model, tokenizer, sources, decode)
    assert stats["teacher"] == TEACHER
    assert stats["checkpoint_sha256"] == teacher["checkpoint"]["sha256"]
    assert stats["decode"] == {"beam_size": 2, "length_penalty": 1.4, "max_length": 12}
    assert stats["sentences"] == 40 and stats["shards"] == 3
    assert stats["files"]["train.en"] == sha256_file(output / "train.en")
    assert json.loads(Path(config.stats_path).read_text()) == stats


def test_finished_shards_are_not_translated_again(
    config: DistillConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    sizes = counting(monkeypatch)
    distill_training_set(config)
    expected = (Path(config.output_dir) / "train.en").read_text()
    (Path(config.output_dir) / "shards" / "00001.en").rename(Path(config.output_dir) / "lost.en")

    distill_training_set(config)

    assert sizes == [15, 15, 10, 15]
    assert (Path(config.output_dir) / "train.en").read_text() == expected


def test_shards_of_another_distillation_are_not_mixed_in(
    config: DistillConfig, tmp_path: Path
) -> None:
    distill_training_set(config)
    changed = tmp_path / "other.tr"
    write_lines(changed, read_lines(Path(config.source))[::-1])
    config.source = str(changed)

    with pytest.raises(ValueError, match="different distillation"):
        distill_training_set(config)


def test_a_changed_teacher_checkpoint_is_refused(
    config: DistillConfig, tmp_path: Path, teacher_study: Path
) -> None:
    results = tmp_path / "results"
    stored = json.loads((teacher_study / "results" / f"{TEACHER}.json").read_text())
    stored["checkpoint"]["sha256"] = "0" * 64
    write_json(results / f"{TEACHER}.json", stored)
    config.results_dir = str(results)

    with pytest.raises(ValueError, match="checkpoint"):
        distill_training_set(config)


def test_output_statistics_describe_the_translations() -> None:
    outputs = ["a b c d", "", "x y x y x y x y x y", "same line"]
    targets = ["a b c d", "something", "x", "same line"]
    sources = ["s s", "s", "s s s s s", "s s"]

    stats = output_statistics(sources, outputs, targets)

    assert stats["sentences"] == 4
    assert stats["empty_outputs"] == 1
    assert stats["outputs_with_repeated_phrases"] == 1
    assert stats["output_words"] == 16
    assert stats["words_per_source_word"] == pytest.approx(16 / 10)
    assert stats["words_per_original_target_word"] == pytest.approx(16 / 8)
    assert 0 < stats["bleu_against_original_targets"] < 100
