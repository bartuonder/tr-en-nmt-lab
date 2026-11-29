import json
import subprocess
import sys
from collections.abc import Callable
from dataclasses import asdict, replace
from pathlib import Path

import pytest
import torch
import yaml

from nmt.checkpoint import load_checkpoint
from nmt.data import load_or_encode, make_batches
from nmt.tokenizer import Tokenizer
from nmt.train import TrainConfig, train


def torchrun(config: TrainConfig, directory: Path) -> str:
    path = directory / "ddp.yaml"
    path.write_text(yaml.safe_dump(asdict(config)), encoding="utf-8")
    command = [sys.executable, "-m", "torch.distributed.run", "--standalone"]
    command += ["--nproc_per_node=2", "-m", "nmt.train", "--config", str(path)]
    result = subprocess.run(command, capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, result.stdout[-3000:] + result.stderr[-3000:]
    return result.stdout


def records(run_dir: Path) -> list[dict]:
    return [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text().splitlines()]


def test_two_processes_train_log_once_and_resume(
    tmp_path: Path, toy_config: Callable[..., TrainConfig]
) -> None:
    run_dir = tmp_path / "run"
    config = toy_config(run_dir, updates=20)

    first = torchrun(config, tmp_path)
    second = torchrun(replace(config, updates=40), tmp_path)

    logged = [(record["kind"], record["update"]) for record in records(run_dir)]
    # One writer: no record appears twice.
    assert len(logged) == len(set(logged))
    assert [u for kind, u in logged if kind == "train"] == list(range(5, 45, 5))
    lines = (first + second).splitlines()
    assert sum(line.startswith("train  update      20 ") for line in lines) == 1
    losses = [record["loss"] for record in records(run_dir) if record["kind"] == "train"]
    assert losses[-1] < 0.8 * losses[0]
    run = json.loads((run_dir / "run.json").read_text())
    assert [(s["world_size"], s["start_update"]) for s in run["sessions"]] == [(2, 0), (2, 20)]
    assert load_checkpoint(run_dir / "checkpoints" / "last.pt")["update"] == 40


def test_two_processes_match_one_process_with_two_accumulation_steps(
    tmp_path: Path, toy_config: Callable[..., TrainConfig]
) -> None:
    base = toy_config(tmp_path / "single", updates=10, accumulation=2, max_tokens=160)
    base = replace(base, model=replace(base.model, dropout=0.0))
    tokenizer = Tokenizer(Path(base.tokenizer))
    lengths = [
        load_or_encode(Path(path), tokenizer, Path(base.cache_dir)).lengths + 1
        for path in (base.train_source, base.train_target)
    ]
    batches = make_batches(*lengths, base.max_tokens, seed=base.seed, epoch=0)
    # With an even count that outlasts the run, both layouts see the same pairs of batches.
    assert len(batches) % 2 == 0 and len(batches) >= 20, len(batches)

    train(base)
    torchrun(replace(base, run_dir=str(tmp_path / "pair"), accumulation=1), tmp_path)

    single = load_checkpoint(tmp_path / "single" / "checkpoints" / "last.pt")["model"]
    pair = load_checkpoint(tmp_path / "pair" / "checkpoints" / "last.pt")["model"]
    for name, value in pair.items():
        torch.testing.assert_close(value, single[name], rtol=0, atol=1e-5, msg=name)
    # Adam hides a wrong gradient scale in the weights, but not in the gradient norm.
    norms = [
        [r["grad_norm"] for r in records(tmp_path / run) if r["kind"] == "train"]
        for run in ("single", "pair")
    ]
    assert norms[1] == pytest.approx(norms[0], rel=1e-5)
