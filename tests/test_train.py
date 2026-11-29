import copy
import json
import math
import time
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import pytest
import torch
import yaml

from nmt.checkpoint import load_checkpoint, load_model
from nmt.config import load_config
from nmt.data import ParallelDataset, TokenCorpus
from nmt.distributed import process_group
from nmt.files import sha256_file
from nmt.model import count_parameters
from nmt.tokenizer import PAD_ID
from nmt.train import (
    BatchStream,
    TrainConfig,
    Trainer,
    ValidationConfig,
    learning_rate,
    sequence_loss,
    train,
)

Build = Callable[..., TrainConfig]


def metrics(run_dir: Path, kind: str) -> list[dict]:
    lines = (run_dir / "metrics.jsonl").read_text().splitlines()
    return [record for record in map(json.loads, lines) if record["kind"] == kind]


def weights(run_dir: Path) -> dict[str, torch.Tensor]:
    return load_checkpoint(run_dir / "checkpoints" / "last.pt")["model"]


def assert_same_weights(first: Path, second: Path) -> None:
    expected = weights(first)
    for name, value in weights(second).items():
        assert torch.equal(value, expected[name]), name


@pytest.mark.parametrize(
    ("update", "expected"), [(1, 0.01), (50, 0.5), (100, 1.0), (400, 0.5), (900, 1 / 3)]
)
def test_learning_rate_warms_up_then_decays_with_the_inverse_square_root(
    update: int, expected: float
) -> None:
    assert learning_rate(update, peak=1.0, warmup=100) == pytest.approx(expected)


@pytest.mark.parametrize("smoothing", [0.0, 0.1])
def test_loss_is_summed_over_non_padding_targets(smoothing: float) -> None:
    logits = torch.randn(2, 4, 7, generator=torch.Generator().manual_seed(0))
    target = torch.tensor([[4, 5, 3, PAD_ID], [6, 3, PAD_ID, PAD_ID]])

    loss = sequence_loss(logits, target, smoothing)

    expected = 0.0
    for row, column in (target != PAD_ID).nonzero().tolist():
        log_probs = logits[row, column].log_softmax(-1)
        correct = -log_probs[target[row, column]]
        expected += (1 - smoothing) * correct - smoothing * log_probs.mean()
    assert loss.item() == pytest.approx(expected.item(), rel=1e-6)


def random_dataset(size: int) -> ParallelDataset:
    sides = [
        TokenCorpus.from_sequences([[4 + i % 7] * (1 + (i * k) % 9) for i in range(size)])
        for k in (1, 3)
    ]
    return ParallelDataset(*sides)


def test_batch_stream_continues_across_epochs_and_resumes_anywhere() -> None:
    dataset = random_dataset(60)
    stream = BatchStream(dataset, 40, seed=1)
    states, batches = [], []
    for _ in range(40):
        states.append((stream.epoch, stream.position))
        batches.append(stream.next_batch())

    assert stream.epoch >= 2
    for start in (0, 3, 17, 29):
        resumed = BatchStream(dataset, 40, 1, epoch=states[start][0], position=states[start][1])
        for expected in batches[start : start + 10]:
            for first, second in zip(resumed.next_batch(), expected, strict=True):
                assert torch.equal(first, second)


def test_training_reduces_the_loss_and_records_the_run(tmp_path: Path, toy_config: Build) -> None:
    config = toy_config(
        tmp_path,
        updates=60,
        log_every=10,
        validation=ValidationConfig(every=30, bleu_sentences=10, max_length=12),
    )

    summary = train(config)

    losses = [record["loss"] for record in metrics(tmp_path, "train")]
    assert losses[-1] < 0.8 * losses[0]
    assert [record["update"] for record in metrics(tmp_path, "train")] == [10, 20, 30, 40, 50, 60]
    valid = metrics(tmp_path, "valid")
    assert [record["update"] for record in valid] == [30, 60]
    assert valid[-1]["ppl"] == pytest.approx(math.exp(valid[-1]["nll"]))
    assert {"loss", "bleu", "chrf"} <= set(valid[-1])
    for record in metrics(tmp_path, "train"):
        assert record["target_tokens_per_second"] > 0
        assert record["epoch"] > 0

    run = json.loads((tmp_path / "run.json").read_text())
    assert run["seed"] == 1
    assert run["sessions"][0]["git_commit"]
    assert run["tokenizer_sha256"] == sha256_file(Path(config.tokenizer))
    assert run["data_sha256"]["train_source"] == sha256_file(Path(config.train_source))
    saved = load_config(TrainConfig, tmp_path / "config.yaml")
    assert saved.model.vocab_size == 64
    assert yaml.safe_load((tmp_path / "config.yaml").read_text())["updates"] == 60

    best, payload = load_model(tmp_path / "checkpoints" / "best.pt")
    assert payload["bleu"] == summary["best_bleu"] == max(record["bleu"] for record in valid)
    assert run["parameters"] == count_parameters(best)
    assert summary["update"] == 60
    assert summary["target_tokens"] > 0 and summary["train_seconds"] > 0
    assert json.loads((tmp_path / "summary.json").read_text()) == summary


def test_resuming_gives_exactly_the_uninterrupted_result(tmp_path: Path, toy_config: Build) -> None:
    train(toy_config(tmp_path / "straight", accumulation=2))
    train(toy_config(tmp_path / "split", accumulation=2, updates=13))
    middle = load_checkpoint(tmp_path / "split" / "checkpoints" / "last.pt")
    assert middle["update"] == 13 and middle["position"] > 0

    train(toy_config(tmp_path / "split", accumulation=2))

    assert_same_weights(tmp_path / "straight", tmp_path / "split")
    run = json.loads((tmp_path / "split" / "run.json").read_text())
    assert [session["start_update"] for session in run["sessions"]] == [0, 13]


def test_an_interrupted_run_loses_only_the_work_since_the_last_timed_save(
    tmp_path: Path, toy_config: Build, monkeypatch: pytest.MonkeyPatch
) -> None:
    no_validation = ValidationConfig(every=1000, bleu_sentences=10, max_length=12)
    straight = train(toy_config(tmp_path / "straight", validation=no_validation))
    now = [0.0]
    taken = [0]
    original = BatchStream.next_batch

    def slow_then_killed(stream: BatchStream) -> object:
        taken[0] += 1
        if taken[0] == 11:
            raise KeyboardInterrupt
        now[0] += 180
        return original(stream)

    config = toy_config(tmp_path / "killed", validation=no_validation, save_minutes=10)
    with monkeypatch.context() as patch:
        patch.setattr(BatchStream, "next_batch", slow_then_killed)
        with pytest.raises(KeyboardInterrupt):
            train(config, clock=lambda: now[0])

    # Three minutes per update: saved after updates 4 and 8.
    assert load_checkpoint(tmp_path / "killed" / "checkpoints" / "last.pt")["update"] == 8
    resumed = train(config, clock=lambda: now[0])
    assert_same_weights(tmp_path / "straight", tmp_path / "killed")
    # The totals cover every update, also those between the last log line and the checkpoint.
    assert resumed["target_tokens"] == straight["target_tokens"]


def test_training_time_leaves_out_validation_and_saving(
    tmp_path: Path, toy_config: Build, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = [0.0]
    next_batch, validate = BatchStream.next_batch, Trainer._validate

    def timed_batch(stream: BatchStream) -> object:
        now[0] += 2
        return next_batch(stream)

    def slow_validation(trainer: Trainer, tracker: object) -> None:
        now[0] += 1000
        validate(trainer, tracker)

    monkeypatch.setattr(BatchStream, "next_batch", timed_batch)
    monkeypatch.setattr(Trainer, "_validate", slow_validation)

    summary = train(toy_config(tmp_path, updates=25), clock=lambda: now[0])

    assert summary["train_seconds"] == pytest.approx(50)
    speeds = [record["updates_per_second"] for record in metrics(tmp_path, "train")]
    assert speeds == pytest.approx([0.5] * 5)


def test_gradients_are_averaged_per_target_token(tmp_path: Path, toy_config: Build) -> None:
    config = toy_config(tmp_path, accumulation=3)
    config = replace(
        config,
        model=replace(config.model, dropout=0.0),
        optimizer=replace(config.optimizer, clip_norm=1e9),
    )
    with process_group("cpu") as process:
        trainer = Trainer(config, process, time.monotonic)
        reference = copy.deepcopy(trainer.model)
        stream = BatchStream(trainer.stream.dataset, config.max_tokens, config.seed)
        batches = [stream.next_batch() for _ in range(3)]
        trainer._step(trainer._new_interval())

    counts = [int((batch.target_output != PAD_ID).sum()) for batch in batches]
    assert len(set(counts)) > 1
    loss = sum(
        sequence_loss(
            reference(batch.source, batch.target_input),
            batch.target_output,
            config.optimizer.label_smoothing,
        )
        for batch in batches
    )
    (loss / sum(counts)).backward()
    for (name, actual), expected in zip(
        trainer.model.named_parameters(), reference.parameters(), strict=True
    ):
        torch.testing.assert_close(actual.grad, expected.grad, msg=name)


def test_another_seed_gives_another_model(tmp_path: Path, toy_config: Build) -> None:
    train(toy_config(tmp_path / "a", updates=5))
    train(toy_config(tmp_path / "b", updates=5, seed=2))

    assert not torch.equal(
        weights(tmp_path / "a")["embedding.weight"], weights(tmp_path / "b")["embedding.weight"]
    )


def test_a_finished_run_does_nothing_more(tmp_path: Path, toy_config: Build) -> None:
    first = train(toy_config(tmp_path, updates=10))
    log = (tmp_path / "metrics.jsonl").read_text()
    stamp = sha256_file(tmp_path / "checkpoints" / "last.pt")

    second = train(toy_config(tmp_path, updates=10))

    assert (tmp_path / "metrics.jsonl").read_text() == log
    assert sha256_file(tmp_path / "checkpoints" / "last.pt") == stamp
    assert second["update"] == first["update"] == 10


@pytest.mark.parametrize(
    ("change", "name"),
    [({"seed": 2}, "seed"), ({"max_tokens": 64}, "max_tokens"), ({"accumulation": 2}, "accum")],
)
def test_resuming_with_a_different_recipe_is_refused(
    tmp_path: Path, toy_config: Build, change: dict, name: str
) -> None:
    train(toy_config(tmp_path, updates=3))
    before = (tmp_path / "config.yaml").read_text()

    with pytest.raises(ValueError, match=name):
        train(toy_config(tmp_path, updates=6, **change))

    assert (tmp_path / "config.yaml").read_text() == before


def test_snapshots_are_kept_and_the_last_ones_averaged(tmp_path: Path, toy_config: Build) -> None:
    train(toy_config(tmp_path, updates=20, snapshot_every=5, average_last=2))
    checkpoints = tmp_path / "checkpoints"

    names = sorted(path.name for path in checkpoints.glob("update_*.pt"))
    assert names == [f"update_{u:08d}.pt" for u in (5, 10, 15, 20)]
    averaged = load_checkpoint(checkpoints / "averaged.pt")
    assert averaged["averaged_from"] == names[-2:]
    last_two = [load_checkpoint(checkpoints / name)["model"] for name in names[-2:]]
    for key, value in averaged["model"].items():
        torch.testing.assert_close(value, (last_two[0][key] + last_two[1][key]) / 2)


def test_offline_tracking_records_the_wandb_run(
    tmp_path: Path, toy_config: Build, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in ("WANDB_CACHE_DIR", "WANDB_CONFIG_DIR", "WANDB_DATA_DIR", "WANDB_MODE"):
        monkeypatch.delenv(name, raising=False)

    train(toy_config(tmp_path, updates=5, wandb="offline"))

    run_id = json.loads((tmp_path / "run.json").read_text())["sessions"][0]["wandb_id"]
    assert list((tmp_path / "wandb").glob(f"offline-run-*-{run_id}"))


def test_a_loss_that_is_not_finite_stops_the_run(
    tmp_path: Path, toy_config: Build, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "nmt.train.sequence_loss", lambda logits, target, smoothing: logits.sum() * float("nan")
    )

    with pytest.raises(FloatingPointError, match="update 5"):
        train(toy_config(tmp_path))


@pytest.mark.parametrize(
    "change", [{"updates": 0}, {"accumulation": 0}, {"log_every": 0}, {"average_last": 2}]
)
def test_invalid_settings_are_rejected(tmp_path: Path, toy_config: Build, change: dict) -> None:
    with pytest.raises(ValueError):
        train(toy_config(tmp_path, **change))
