"""Sequence-level distillation: translate the training sources with the teacher.

The work is split into shards. A launch continues after the last finished shard, so it can be
restarted at any time.
"""

import argparse
import json
import re
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from sacrebleu.metrics import BLEU

from nmt.checkpoint import load_model
from nmt.config import add_config_args, load_config
from nmt.decode import DecodeConfig
from nmt.evaluate import translate
from nmt.files import read_lines, sha256_file, write_json, write_lines
from nmt.provenance import git_commit
from nmt.runtime import Device, Precision, prefer_expandable_segments, resolve_device
from nmt.tokenizer import Tokenizer
from nmt.watchdog import read_restarts

# A phrase of one to four words that occurs four times in a row.
_REPETITION = re.compile(r"(?<!\S)(\S+(?: \S+){0,3}?)(?: \1){3}(?!\S)")


@dataclass
class DistillConfig:
    # Names the teacher run (written by the teacher check).
    teacher: str = "results/teacher.json"
    results_dir: str = "results/runs"
    source: str = "data/wmt16_tr_en/train.tr"
    # The real translations, used only to describe the teacher's output.
    targets: str = "data/wmt16_tr_en/train.en"
    output_dir: str = "data/distill/teacher"
    stats_path: str = "results/m6/distill.json"
    restart_log: str = "runs/distill/restarts.jsonl"
    shard_size: int = 5000
    max_tokens: int = 4000
    precision: Precision = "fp32"
    device: Device = "auto"


def distill_training_set(config: DistillConfig) -> dict[str, Any]:
    """Write ``train.tr`` and ``train.en`` with the teacher's translations and describe them."""
    commit = git_commit()
    teacher_name = json.loads(Path(config.teacher).read_text(encoding="utf-8"))["teacher"]
    teacher_path = Path(config.results_dir) / f"{teacher_name}.json"
    teacher = json.loads(teacher_path.read_text(encoding="utf-8"))
    checkpoint = Path(teacher["checkpoint"]["path"])
    if sha256_file(checkpoint) != teacher["checkpoint"]["sha256"]:
        raise ValueError(f"{checkpoint} is not the checkpoint that {teacher_path} scored")
    # The teacher decodes as it was selected on validation data.
    decode = DecodeConfig(
        teacher["decode"]["beam_size"],
        teacher["selection"]["length_penalty"],
        teacher["decode"]["max_length"],
    )
    tokenizer = Tokenizer(Path(teacher["tokenizer"]))
    sources = read_lines(Path(config.source))
    manifest = {
        "teacher": teacher_name,
        "checkpoint_sha256": teacher["checkpoint"]["sha256"],
        "tokenizer_sha256": sha256_file(tokenizer.model_path),
        "source_sha256": sha256_file(Path(config.source)),
        "decode": asdict(decode),
        "precision": config.precision,
        "shard_size": config.shard_size,
    }
    output_dir = Path(config.output_dir)
    _claim(output_dir / "manifest.json", manifest)

    shards = range(0, len(sources), config.shard_size)
    model = None
    for number, start in enumerate(shards):
        path = output_dir / "shards" / f"{number:05d}.en"
        timing = path.with_suffix(".json")
        chunk = sources[start : start + config.shard_size]
        if path.exists() and timing.exists():
            continue
        if model is None:
            model, _ = load_model(checkpoint, resolve_device(config.device))
        began = time.monotonic()
        outputs = translate(model, tokenizer, chunk, decode, config.max_tokens, config.precision)
        write_lines(path, outputs)
        seconds = time.monotonic() - began
        write_json(timing, {"seconds": seconds})
        print(
            f"shard {number + 1}/{len(shards)}: {len(chunk)} sentences in {seconds:.0f}s",
            flush=True,
        )

    outputs, seconds = [], 0.0
    for number in range(len(shards)):
        path = output_dir / "shards" / f"{number:05d}.en"
        outputs += read_lines(path)
        seconds += json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))["seconds"]
    if len(outputs) != len(sources):
        raise ValueError(f"{len(outputs)} translations for {len(sources)} sources")
    write_lines(output_dir / "train.tr", sources)
    write_lines(output_dir / "train.en", outputs)
    stats = {
        "git_commit": commit,
        **manifest,
        "shards": len(shards),
        "translation_seconds": seconds,
        "restarts": read_restarts(Path(config.restart_log)),
        **output_statistics(sources, outputs, read_lines(Path(config.targets))),
        "files": {name: sha256_file(output_dir / name) for name in ("train.tr", "train.en")},
    }
    write_json(Path(config.stats_path), stats)
    return stats


def output_statistics(
    sources: Sequence[str], outputs: Sequence[str], targets: Sequence[str]
) -> dict[str, Any]:
    """Describe the translations that students will learn from."""
    words = sum(len(line.split()) for line in outputs)
    return {
        "sentences": len(outputs),
        "empty_outputs": sum(not line.strip() for line in outputs),
        "outputs_with_repeated_phrases": sum(bool(_REPETITION.search(line)) for line in outputs),
        "output_words": words,
        "words_per_source_word": words / sum(len(line.split()) for line in sources),
        "words_per_original_target_word": words / sum(len(line.split()) for line in targets),
        # On the teacher's own training data, so it is not a measure of translation quality.
        "bleu_against_original_targets": BLEU().corpus_score(list(outputs), [list(targets)]).score,
    }


def _claim(path: Path, manifest: dict[str, Any]) -> None:
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != manifest:
            raise ValueError(f"{path.parent} holds shards of a different distillation")
        return
    write_json(path, manifest)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_config_args(parser)
    args = parser.parse_args()
    prefer_expandable_segments()
    stats = distill_training_set(load_config(DistillConfig, args.config, args.overrides))
    print(
        f"{stats['sentences']} sentences from {stats['teacher']}, "
        f"{stats['empty_outputs']} empty, {stats['translation_seconds'] / 60:.1f} min",
        flush=True,
    )


if __name__ == "__main__":
    main()
