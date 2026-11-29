"""Translate a file with beam search and score it with sacreBLEU and chrF++."""

import argparse
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sacrebleu.metrics import BLEU, CHRF
from sacrebleu.significance import PairedTest
from torch.nn.utils.rnn import pad_sequence

from nmt.checkpoint import load_model
from nmt.config import add_config_args, load_config
from nmt.data import make_batches
from nmt.decode import DecodeConfig, beam_search
from nmt.files import read_lines, sha256_file, write_json, write_lines
from nmt.model import Transformer, count_parameters
from nmt.provenance import git_commit
from nmt.runtime import Device, Precision, autocast, resolve_device
from nmt.tokenizer import EOS_ID, PAD_ID, Tokenizer


@dataclass
class EvaluateConfig:
    checkpoint: str
    tokenizer: str
    source: str
    # Writes <output_prefix>.hyp and <output_prefix>.json.
    output_prefix: str
    reference: str | None = None
    decode: DecodeConfig = field(default_factory=DecodeConfig)
    # Source tokens per batch, before multiplying by the beam size.
    max_tokens: int = 4000
    device: Device = "auto"
    precision: Precision = "fp32"
    lowercase: bool = False


def translate(
    model: Transformer,
    tokenizer: Tokenizer,
    lines: Sequence[str],
    decode: DecodeConfig,
    max_tokens: int = 4000,
    precision: Precision = "fp32",
    max_sentences: int = 128,
) -> list[str]:
    """Translate lines in batches of similar length and return them in their input order."""
    device = model.embedding.weight.device
    sources = [torch.tensor([*ids, EOS_ID]) for ids in tokenizer.encode(lines)]
    lengths = np.array([len(source) for source in sources], dtype=np.int64)
    outputs: list[list[int]] = [[] for _ in sources]
    # A line longer than the budget still has to be translated.
    budget = max(max_tokens, int(lengths.max(initial=0)))
    # Short sentences would otherwise fill the token budget with hundreds of rows, and the
    # decoder cache grows with rows x beams x output length.
    batches = [
        batch[start : start + max_sentences]
        for batch in make_batches(lengths, lengths, budget, seed=0, epoch=0)
        for start in range(0, len(batch), max_sentences)
    ]
    for batch in batches:
        padded = pad_sequence([sources[i] for i in batch], batch_first=True, padding_value=PAD_ID)
        with autocast(device, precision):
            hypotheses = beam_search(model, padded.to(device), decode)
        for index, hypothesis in zip(batch, hypotheses, strict=True):
            outputs[index] = hypothesis.tokens
    return tokenizer.decode(outputs)


def score(
    hypotheses: Sequence[str], references: Sequence[str], lowercase: bool = False
) -> dict[str, dict[str, Any]]:
    """Score detokenized hypotheses against raw references."""
    if not references or len(hypotheses) != len(references):
        raise ValueError(f"{len(hypotheses)} hypotheses for {len(references)} references")
    results = {}
    for key, metric in _metrics(lowercase).items():
        value = metric.corpus_score(list(hypotheses), [list(references)])
        signature = metric.get_signature().format()
        results[key] = {"name": value.name, "score": value.score, "signature": signature}
    return results


def paired_bootstrap(
    baseline: Sequence[str],
    system: Sequence[str],
    references: Sequence[str],
    samples: int = 1000,
) -> dict[str, dict[str, Any]]:
    """Compare two outputs for the same sources by resampling sentences (sacreBLEU's test)."""
    metrics = _metrics(lowercase=False)
    signatures, scores = PairedTest(
        [("baseline", list(baseline)), ("system", list(system))],
        metrics=metrics,
        references=[list(references)],
        test_type="bs",
        n_samples=samples,
    )()
    results = {}
    for key, name in (("bleu", "BLEU"), ("chrf", "chrF2++")):
        first, second = scores[name]
        # sacreBLEU counts resamples strictly above the observed difference, which gives the
        # smallest possible p-value when the two scores are equal. No difference, no evidence.
        p_value = 1.0 if first.score == second.score else second.p_value
        results[key] = {
            "baseline": first.score,
            "system": second.score,
            "p_value": p_value,
            "baseline_ci": [first.mean - first.ci, first.mean + first.ci],
            "system_ci": [second.mean - second.ci, second.mean + second.ci],
            "signature": signatures[name].format(),
        }
    return results


def evaluate(config: EvaluateConfig) -> dict[str, Any]:
    commit = git_commit()
    device = resolve_device(config.device)
    tokenizer = Tokenizer(Path(config.tokenizer))
    model, payload = load_model(Path(config.checkpoint), device)
    tokenizer_checksum = sha256_file(tokenizer.model_path)
    if payload["tokenizer_sha256"] != tokenizer_checksum:
        raise ValueError(f"{config.checkpoint} was trained with a different tokenizer")

    lines = read_lines(Path(config.source))
    start = time.perf_counter()
    hypotheses = translate(
        model, tokenizer, lines, config.decode, config.max_tokens, config.precision
    )
    seconds = time.perf_counter() - start
    hypothesis_path = Path(f"{config.output_prefix}.hyp")
    write_lines(hypothesis_path, hypotheses)

    result = {
        "git_commit": commit,
        "checkpoint": config.checkpoint,
        "checkpoint_sha256": sha256_file(Path(config.checkpoint)),
        "update": payload["update"],
        "parameters": count_parameters(model),
        "tokenizer": config.tokenizer,
        "tokenizer_sha256": tokenizer_checksum,
        "source": config.source,
        "source_sha256": sha256_file(Path(config.source)),
        "hypotheses": str(hypothesis_path),
        "hypotheses_sha256": sha256_file(hypothesis_path),
        "sentences": len(lines),
        "decode": asdict(config.decode),
        "device": device.type,
        "precision": config.precision,
        "seconds": seconds,
    }
    if config.reference is not None:
        references = read_lines(Path(config.reference))
        result["reference"] = config.reference
        result["reference_sha256"] = sha256_file(Path(config.reference))
        result["metrics"] = score(hypotheses, references, config.lowercase)
    write_json(Path(f"{config.output_prefix}.json"), result)
    return result


def _metrics(lowercase: bool) -> dict[str, BLEU | CHRF]:
    # word_order=2 turns chrF into chrF++.
    return {"bleu": BLEU(lowercase=lowercase), "chrf": CHRF(word_order=2, lowercase=lowercase)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_config_args(parser)
    args = parser.parse_args()
    result = evaluate(load_config(EvaluateConfig, args.config, args.overrides))
    print(f"{result['sentences']} sentences in {result['seconds']:.1f}s -> {result['hypotheses']}")
    for metric in result.get("metrics", {}).values():
        print(f"{metric['name']} = {metric['score']:.2f}  [{metric['signature']}]")


if __name__ == "__main__":
    main()
