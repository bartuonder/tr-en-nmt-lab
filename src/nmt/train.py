"""Training loop for one process or torchrun, resumable at any update.

An update is one optimizer step over ``accumulation`` batches on every process.
"""

import argparse
import contextlib
import math
import os
import platform
import sys
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch import Tensor
from torch.nn.parallel import DistributedDataParallel

from nmt.checkpoint import (
    average_checkpoints,
    load_checkpoint,
    model_checkpoint,
    save_checkpoint,
)
from nmt.config import add_config_args, load_config
from nmt.data import Batch, ParallelDataset, collate, load_or_encode, make_batches
from nmt.decode import DecodeConfig
from nmt.distributed import Process, process_group
from nmt.evaluate import score, translate
from nmt.files import atomic_path, read_lines, sha256_file, write_json
from nmt.model import ModelConfig, Transformer, count_parameters
from nmt.provenance import git_commit
from nmt.runtime import Device, Precision, autocast, prefer_expandable_segments
from nmt.tokenizer import PAD_ID, Tokenizer
from nmt.tracking import Tracker, WandbMode, record_session

GIB = 1024**3


@dataclass
class OptimizerConfig:
    peak_lr: float = 5e-4
    warmup_updates: int = 4000
    beta1: float = 0.9
    beta2: float = 0.98
    eps: float = 1e-9
    weight_decay: float = 1e-4
    clip_norm: float = 1.0
    label_smoothing: float = 0.1


@dataclass
class ValidationConfig:
    # In updates. The last update is always validated.
    every: int = 1000
    # Size of the fixed validation subset translated greedily for BLEU.
    bleu_sentences: int = 500
    max_tokens: int = 4000
    max_length: int = 256


@dataclass
class TrainConfig:
    run_dir: str
    tokenizer: str = "data/tokenizers/bpe_8000.model"
    train_source: str = "data/wmt16_tr_en/train.tr"
    train_target: str = "data/wmt16_tr_en/train.en"
    valid_source: str = "data/wmt16_tr_en/valid.tr"
    valid_target: str = "data/wmt16_tr_en/valid.en"
    cache_dir: str = "data/cache"
    seed: int = 1
    updates: int = 50000
    # Padded tokens per side in one batch of one process.
    max_tokens: int = 8000
    accumulation: int = 1
    # vocab_size is taken from the tokenizer.
    model: ModelConfig = field(default_factory=ModelConfig)
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    validation: ValidationConfig = field(default_factory=ValidationConfig)
    device: Device = "auto"
    precision: Precision = "bf16"
    threads: int | None = None
    log_every: int = 50
    # last.pt is also written this often, so an interruption loses little work.
    save_minutes: float = 10.0
    # Keep a weights-only checkpoint every this many updates (0: never). None are deleted.
    snapshot_every: int = 0
    # Average this many of the latest snapshots when training ends (0: do not).
    average_last: int = 0
    wandb: WandbMode = "offline"
    wandb_project: str = "tr-en-nmt-lab"


def learning_rate(update: int, peak: float, warmup: int) -> float:
    """Rise linearly to ``peak`` at update ``warmup``, then decay with 1/sqrt(update)."""
    return peak * min(update / warmup, math.sqrt(warmup / update))


def sequence_loss(logits: Tensor, target: Tensor, label_smoothing: float) -> Tensor:
    """Summed cross-entropy over the non-padding targets."""
    return F.cross_entropy(
        logits.flatten(0, 1),
        target.flatten(),
        ignore_index=PAD_ID,
        label_smoothing=label_smoothing,
        reduction="sum",
    )


class BatchStream:
    """Endless batches of one rank. (epoch, position) is enough to continue exactly."""

    def __init__(
        self,
        dataset: ParallelDataset,
        max_tokens: int,
        seed: int,
        rank: int = 0,
        world_size: int = 1,
        epoch: int = 0,
        position: int = 0,
    ) -> None:
        self.dataset = dataset
        self.max_tokens = max_tokens
        self.seed = seed
        self.rank = rank
        self.world_size = world_size
        self.epoch = epoch
        self.position = position
        self._batches = self._plan()

    @property
    def epochs_done(self) -> float:
        return self.epoch + self.position / len(self._batches)

    def next_batch(self) -> Batch:
        if self.position >= len(self._batches):
            self.epoch, self.position = self.epoch + 1, 0
            self._batches = self._plan()
        indices = self._batches[self.position]
        self.position += 1
        return collate([self.dataset[i] for i in indices])

    def _plan(self) -> list[list[int]]:
        return make_batches(
            self.dataset.source_lengths,
            self.dataset.target_lengths,
            self.max_tokens,
            seed=self.seed,
            epoch=self.epoch,
            rank=self.rank,
            world_size=self.world_size,
        )


@dataclass
class _Interval:
    """Sums since the last log line."""

    start: float
    loss: Tensor
    target_tokens: int = 0
    source_tokens: int = 0
    grad_norm: float = 0.0
    updates: int = 0


class Trainer:
    def __init__(self, config: TrainConfig, process: Process, clock: Callable[[], float]) -> None:
        _validate_settings(config)
        self.process = process
        self.clock = clock
        self.run_dir = Path(config.run_dir)
        self.last_path = self.run_dir / "checkpoints" / "last.pt"
        if config.threads is not None:
            torch.set_num_threads(config.threads)
        self.tokenizer = Tokenizer(Path(config.tokenizer))
        model_config = replace(config.model, vocab_size=self.tokenizer.vocab_size)
        self.config = replace(config, model=model_config)

        train_data = self._load_data(config.train_source, config.train_target)
        self.valid_data = self._load_data(config.valid_source, config.valid_target)
        torch.manual_seed(config.seed)
        self.model = Transformer(model_config).to(process.device)
        optimizer = config.optimizer
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=0.0,
            betas=(optimizer.beta1, optimizer.beta2),
            eps=optimizer.eps,
            weight_decay=optimizer.weight_decay,
            fused=process.device.type == "cuda",
        )
        self.checksums = {
            name: sha256_file(Path(getattr(config, name)))
            for name in (
                "tokenizer",
                "train_source",
                "train_target",
                "valid_source",
                "valid_target",
            )
        }
        self.update = 0
        self.best_bleu = -math.inf
        self.best_update = 0
        # Totals over all launches, without validation and checkpoint time.
        self.train_seconds = 0.0
        self.target_tokens = 0
        epoch, position = self._restore() if self.last_path.exists() else (0, 0)
        self.start_update = self.update
        self.stream = BatchStream(
            train_data,
            config.max_tokens,
            config.seed,
            process.rank,
            process.world_size,
            epoch,
            position,
        )
        self.forward_model: torch.nn.Module = self.model
        if process.world_size > 1:
            ids = [process.device.index] if process.device.type == "cuda" else None
            self.forward_model = DistributedDataParallel(self.model, device_ids=ids)

    def run(self) -> dict[str, Any]:
        config, process = self.config, self.process
        tracker = None
        if process.is_main:
            self.run_dir.mkdir(parents=True, exist_ok=True)
        # Every rank has checked for a checkpoint before rank 0 can write one.
        process.barrier()
        if self.update >= config.updates:
            if process.is_main:
                print(f"{self.run_dir} already has {self.update} updates; nothing to do")
            return self._summary()
        if process.is_main:
            tracker = Tracker(self.run_dir, config.wandb, config.wandb_project, asdict(config))
            self._record_launch(tracker)
        try:
            self._loop(tracker)
            summary = self._summary()
            if tracker is not None:
                write_json(self.run_dir / "summary.json", summary)
                self._average(tracker)
        finally:
            if tracker is not None:
                tracker.close()
        process.barrier()
        return summary

    def _loop(self, tracker: Tracker | None) -> None:
        config = self.config
        if self.process.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        self.forward_model.train()
        interval = self._new_interval()
        last_save = mark = self.clock()
        while self.update < config.updates:
            self._step(interval)
            if self.update % config.log_every == 0 or self.update == config.updates:
                self._log(interval, tracker)
                interval = self._new_interval()
            pause = self.clock()
            self.train_seconds += pause - mark
            validate = self.update % config.validation.every == 0 or self.update == config.updates
            if tracker is not None:
                if config.snapshot_every and self.update % config.snapshot_every == 0:
                    self._save_weights(f"update_{self.update:08d}.pt")
                if validate:
                    self._validate(tracker)
                if validate or self.clock() - last_save >= config.save_minutes * 60:
                    self._save_state()
                    last_save = self.clock()
            if validate:
                # The other ranks wait here so that waiting is not counted as training.
                self.process.barrier()
            # Validation and saving are not training time.
            mark = self.clock()
            interval.start += mark - pause

    def _step(self, interval: _Interval) -> None:
        config, process = self.config, self.process
        batches = [self.stream.next_batch() for _ in range(config.accumulation)]
        target_tokens = sum(int((b.target_output != PAD_ID).sum()) for b in batches)
        source_tokens = sum(int((b.source != PAD_ID).sum()) for b in batches)
        # Gradients are averaged per target token over every batch of every rank.
        (total_tokens,) = process.sum([target_tokens])
        # Dropout depends only on (seed, update, rank), so a resumed run repeats it.
        state = np.random.SeedSequence((config.seed, self.update, process.rank)).generate_state(1)
        torch.manual_seed(int(state[0]))
        self.optimizer.zero_grad(set_to_none=True)
        for index, batch in enumerate(batches):
            source, target_input, target_output = (
                tensor.to(process.device, non_blocking=True) for tensor in batch
            )
            skip_sync = process.world_size > 1 and index < len(batches) - 1
            context = self.forward_model.no_sync() if skip_sync else contextlib.nullcontext()
            with context:
                with autocast(process.device, config.precision):
                    logits = self.forward_model(source, target_input)
                    loss = sequence_loss(logits, target_output, config.optimizer.label_smoothing)
                # DDP averages over ranks, hence the factor world_size.
                (loss * process.world_size / total_tokens).backward()
            interval.loss += loss.detach()
        norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), config.optimizer.clip_norm)
        self.update += 1
        rate = learning_rate(self.update, config.optimizer.peak_lr, config.optimizer.warmup_updates)
        for group in self.optimizer.param_groups:
            group["lr"] = rate
        self.optimizer.step()
        # Totals are kept per update so that every checkpoint holds them completely.
        self.target_tokens += int(total_tokens)
        interval.target_tokens += target_tokens
        interval.source_tokens += source_tokens
        interval.grad_norm += norm.detach()
        interval.updates += 1

    def _new_interval(self) -> _Interval:
        zero = torch.zeros((), dtype=torch.float64, device=self.process.device)
        return _Interval(start=self.clock(), loss=zero)

    def _log(self, interval: _Interval, tracker: Tracker | None) -> None:
        loss, target, source = self.process.sum(
            [interval.loss.item(), interval.target_tokens, interval.source_tokens]
        )
        # Reading the loss above waited for the device, so the elapsed time is complete.
        seconds = max(self.clock() - interval.start, 1e-9)
        loss_per_token = loss / target
        if not math.isfinite(loss_per_token):
            raise FloatingPointError(f"loss is {loss_per_token} at update {self.update}")
        if tracker is None:
            return
        values = {
            "loss": loss_per_token,
            "lr": self.optimizer.param_groups[0]["lr"],
            "grad_norm": float(interval.grad_norm) / interval.updates,
            "epoch": self.stream.epochs_done,
            "target_tokens_per_second": target / seconds,
            "tokens_per_second": (source + target) / seconds,
            "updates_per_second": interval.updates / seconds,
            **self._peak_memory(),
        }
        tracker.log("train", self.update, values)

    def _validate(self, tracker: Tracker) -> None:
        config, device = self.config, self.process.device
        started = self.clock()
        self.model.eval()
        totals = torch.zeros(2, dtype=torch.float64, device=device)
        tokens = 0
        batches = make_batches(
            self.valid_data.source_lengths,
            self.valid_data.target_lengths,
            max(
                config.validation.max_tokens,
                int(self.valid_data.source_lengths.max()),
                int(self.valid_data.target_lengths.max()),
            ),
            seed=0,
            epoch=0,
        )
        with torch.no_grad(), autocast(device, config.precision):
            for indices in batches:
                batch = collate([self.valid_data[i] for i in indices])
                source, target_input, target_output = (tensor.to(device) for tensor in batch)
                logits = self.model(source, target_input)
                totals[0] += sequence_loss(logits, target_output, config.optimizer.label_smoothing)
                totals[1] += sequence_loss(logits, target_output, 0.0)
                tokens += int((target_output != PAD_ID).sum())
        loss, nll = (totals / tokens).tolist()

        sources = read_lines(Path(config.valid_source))
        references = read_lines(Path(config.valid_target))
        subset = bleu_subset(len(sources), config.validation.bleu_sentences)
        decode = DecodeConfig(beam_size=1, max_length=config.validation.max_length)
        hypotheses = translate(
            self.model,
            self.tokenizer,
            [sources[i] for i in subset],
            decode,
            config.validation.max_tokens,
            config.precision,
        )
        metrics = score(hypotheses, [references[i] for i in subset])
        self.model.train()
        bleu = metrics["bleu"]["score"]
        if bleu > self.best_bleu:
            self.best_bleu, self.best_update = bleu, self.update
            self._save_weights("best.pt", bleu=bleu)
        values = {
            "loss": loss,
            "nll": nll,
            "ppl": math.exp(min(nll, 100)),
            "bleu": bleu,
            "chrf": metrics["chrf"]["score"],
            "epoch": self.stream.epochs_done,
            "seconds": self.clock() - started,
        }
        tracker.log("valid", self.update, values)

    def _load_data(self, source: str, target: str) -> ParallelDataset:
        cache = Path(self.config.cache_dir)
        return ParallelDataset(
            load_or_encode(Path(source), self.tokenizer, cache),
            load_or_encode(Path(target), self.tokenizer, cache),
        )

    def _fingerprint(self) -> dict[str, Any]:
        """Everything that must not change between the launches of one run."""
        config = self.config
        return {
            "model": asdict(config.model),
            "optimizer": asdict(config.optimizer),
            "seed": config.seed,
            "max_tokens": config.max_tokens,
            "accumulation": config.accumulation,
            "world_size": self.process.world_size,
            "precision": config.precision,
            "bleu_sentences": config.validation.bleu_sentences,
            "max_length": config.validation.max_length,
            "checksums": self.checksums,
        }

    def _save_state(self) -> None:
        payload = model_checkpoint(
            self.model,
            tokenizer_sha256=self.checksums["tokenizer"],
            update=self.update,
            optimizer=self.optimizer.state_dict(),
            epoch=self.stream.epoch,
            position=self.stream.position,
            best_bleu=self.best_bleu,
            best_update=self.best_update,
            train_seconds=self.train_seconds,
            target_tokens=self.target_tokens,
            fingerprint=self._fingerprint(),
        )
        save_checkpoint(self.last_path, payload)

    def _save_weights(self, name: str, **extra: Any) -> None:
        payload = model_checkpoint(
            self.model,
            tokenizer_sha256=self.checksums["tokenizer"],
            update=self.update,
            **extra,
        )
        save_checkpoint(self.run_dir / "checkpoints" / name, payload)

    def _restore(self) -> tuple[int, int]:
        state = load_checkpoint(self.last_path, self.process.device)
        current = self._fingerprint()
        changed = [key for key, value in current.items() if state["fingerprint"][key] != value]
        if changed:
            raise ValueError(
                f"{self.last_path} was trained with a different {', '.join(changed)}; "
                "use another run_dir"
            )
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.update = state["update"]
        self.best_bleu, self.best_update = state["best_bleu"], state["best_update"]
        self.train_seconds = state["train_seconds"]
        self.target_tokens = state["target_tokens"]
        return state["epoch"], state["position"]

    def _record_launch(self, tracker: Tracker) -> None:
        config, device = self.config, self.process.device
        with atomic_path(self.run_dir / "config.yaml") as temporary:
            temporary.write_text(yaml.safe_dump(asdict(config), sort_keys=False), encoding="utf-8")
        valid_lines = len(self.valid_data)
        run = {
            "seed": config.seed,
            "parameters": count_parameters(self.model),
            "tokenizer_sha256": self.checksums["tokenizer"],
            "data_sha256": {k: v for k, v in self.checksums.items() if k != "tokenizer"},
            "bleu_subset": bleu_subset(valid_lines, config.validation.bleu_sentences),
        }
        session = {
            "git_commit": git_commit(),
            "started": datetime.now(UTC).isoformat(timespec="seconds"),
            "command": sys.argv,
            "start_update": self.update,
            "world_size": self.process.world_size,
            "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
            "python": platform.python_version(),
            "torch": torch.__version__,
            "pytorch_alloc_conf": os.environ.get("PYTORCH_ALLOC_CONF"),
            "wandb_id": tracker.wandb_id,
        }
        record_session(self.run_dir, run, session)
        tracker.message(
            f"run {self.run_dir}  commit {session['git_commit']}  seed {config.seed}  "
            f"{run['parameters']:,} parameters  {session['device']}  "
            f"from update {self.update} to {config.updates}"
        )

    def _peak_memory(self) -> dict[str, float]:
        if self.process.device.type != "cuda":
            return {}
        return {
            "peak_vram_allocated_gib": torch.cuda.max_memory_allocated() / GIB,
            "peak_vram_reserved_gib": torch.cuda.max_memory_reserved() / GIB,
        }

    def _summary(self) -> dict[str, Any]:
        seconds = self.train_seconds
        return {
            "update": self.update,
            "best_bleu": self.best_bleu,
            "best_update": self.best_update,
            "train_seconds": seconds,
            "target_tokens": self.target_tokens,
            "target_tokens_per_second": self.target_tokens / seconds if seconds else 0.0,
            **self._peak_memory(),
        }

    def _average(self, tracker: Tracker) -> None:
        if not self.config.average_last:
            return
        directory = self.run_dir / "checkpoints"
        snapshots = sorted(directory.glob("update_*.pt"))[-self.config.average_last :]
        if len(snapshots) < self.config.average_last:
            tracker.message(f"averaging only {len(snapshots)} snapshots")
        if snapshots:
            save_checkpoint(directory / "averaged.pt", average_checkpoints(snapshots))


def bleu_subset(size: int, count: int) -> list[int]:
    """Choose the validation lines used for BLEU: the same for every run and seed."""
    chosen = np.random.default_rng(0).permutation(size)[:count]
    return sorted(chosen.tolist())


def _validate_settings(config: TrainConfig) -> None:
    positive = {
        "updates": config.updates,
        "accumulation": config.accumulation,
        "log_every": config.log_every,
        "validation.every": config.validation.every,
        "validation.bleu_sentences": config.validation.bleu_sentences,
        "optimizer.warmup_updates": config.optimizer.warmup_updates,
    }
    wrong = [name for name, value in positive.items() if value < 1]
    if wrong:
        raise ValueError(f"must be at least 1: {', '.join(wrong)}")
    if config.average_last and not config.snapshot_every:
        raise ValueError("average_last needs snapshot_every")


def train(config: TrainConfig, clock: Callable[[], float] = time.monotonic) -> dict[str, Any]:
    """Train or continue the run in ``config.run_dir`` and return its totals."""
    prefer_expandable_segments()
    with process_group(config.device) as process:
        return Trainer(config, process, clock).run()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_config_args(parser)
    args = parser.parse_args()
    train(load_config(TrainConfig, args.config, args.overrides))


if __name__ == "__main__":
    main()
