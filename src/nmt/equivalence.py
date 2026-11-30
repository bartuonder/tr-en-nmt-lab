"""Check that converted models compute what the PyTorch model computes."""

import random
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import torch
from torch.nn.utils.rnn import pad_sequence

from nmt.decode import DecodeConfig
from nmt.engines import CT2Engine, Engine, TorchEngine
from nmt.model import Transformer
from nmt.tokenizer import BOS_ID, EOS_ID, PAD_ID, Tokenizer


def sample_lines(lines: Sequence[str], count: int, seed: int) -> list[str]:
    """A repeatable random sample, in file order."""
    chosen = random.Random(seed).sample(range(len(lines)), min(count, len(lines)))
    return [lines[index] for index in sorted(chosen)]


def translate_all(engine: Engine, lines: Sequence[str], batch_size: int) -> list[str]:
    """Translate in batches of similar length and return the outputs in input order."""
    order = sorted(range(len(lines)), key=lambda index: len(lines[index]))
    outputs = [""] * len(lines)
    for start in range(0, len(order), batch_size):
        batch = order[start : start + batch_size]
        translated = engine.translate_batch([lines[index] for index in batch]).texts
        for index, text in zip(batch, translated, strict=True):
            outputs[index] = text
    return outputs


def compare_probabilities(
    model: Transformer, converted: CT2Engine, lines: Sequence[str], outputs: Sequence[str]
) -> dict[str, float]:
    """Compare both engines on the log-probability of whole outputs.

    Also returns the largest probability the model gives the padding and start tokens at any
    position, which the two decoders remove at different points.
    """
    tokenizer = converted.tokenizer
    device = model.embedding.weight.device
    sources, targets = tokenizer.encode(lines), tokenizer.encode(outputs)

    def pad(rows: list[list[int]]) -> torch.Tensor:
        tensors = [torch.tensor(row) for row in rows]
        return pad_sequence(tensors, batch_first=True, padding_value=PAD_ID).to(device)

    with torch.inference_mode():
        logits = model.eval()(
            pad([[*ids, EOS_ID] for ids in sources]), pad([[BOS_ID, *ids] for ids in targets])
        )
        labels = pad([[*ids, EOS_ID] for ids in targets])
        log_probs = logits.float().log_softmax(-1)
        chosen = log_probs.gather(-1, labels[..., None])[..., 0]
        blocked = log_probs[..., [PAD_ID, BOS_ID]].exp().sum(-1)
    lengths = [len(ids) + 1 for ids in targets]
    ours = [float(row[:length].sum()) for row, length in zip(chosen, lengths, strict=True)]
    pieces = [[converted.vocabulary[i] for i in ids] for ids in targets]
    results = converted.translator.score_batch(converted.source_tokens(lines), pieces)
    theirs = [sum(result.log_probs) for result in results]
    return {
        "max_log_probability_difference": max(
            abs(a - b) for a, b in zip(ours, theirs, strict=True)
        ),
        "max_blocked_probability": max(
            float(row[:length].max()) for row, length in zip(blocked, lengths, strict=True)
        ),
    }


def check_model(
    model: Transformer,
    tokenizer: Tokenizer,
    exports: dict[str, Path],
    decode: DecodeConfig,
    lines: Sequence[str],
    patience: float,
    batch_size: int = 32,
) -> dict[str, Any]:
    """Compare outputs with PyTorch fp32 under several search settings.

    ``exports`` maps a quantization to its directory and must contain ``float32``.
    """
    device = model.embedding.weight.device.type
    settings = {
        # Greedy decoding involves no stopping rule, so it tests the converted weights alone.
        "greedy": (replace(decode, beam_size=1), patience),
        "beam_penalty_1": (replace(decode, length_penalty=1.0), patience),
        "selected": (decode, patience),
        "selected_default_patience": (decode, 1.0),
    }
    reference: dict[str, list[str]] = {}
    comparisons = []
    for name, (config, used) in settings.items():
        reference[name] = translate_all(TorchEngine(model, tokenizer, config), lines, batch_size)
        engine = CT2Engine(exports["float32"], tokenizer, config, device, "float32", used)
        outputs = translate_all(engine, lines, batch_size)
        comparisons.append(_comparison(name, "float32", config, used, reference[name], outputs))
    for quantization, directory in exports.items():
        if quantization != "float32":
            engine = CT2Engine(directory, tokenizer, decode, device, quantization, patience)
            outputs = translate_all(engine, lines, batch_size)
            comparisons.append(
                _comparison(
                    "selected", quantization, decode, patience, reference["selected"], outputs
                )
            )
    engine = CT2Engine(exports["float32"], tokenizer, decode, device, "float32", patience)
    first = list(lines[:batch_size])
    return {
        "sentences": len(lines),
        "comparisons": comparisons,
        **compare_probabilities(model, engine, first, reference["selected"][: len(first)]),
        "log_probability_sentences": len(first),
    }


def _comparison(
    setting: str,
    quantization: str,
    decode: DecodeConfig,
    patience: float,
    expected: list[str],
    outputs: list[str],
) -> dict[str, Any]:
    identical = sum(a == b for a, b in zip(expected, outputs, strict=True))
    return {
        "setting": setting,
        "quantization": quantization,
        "beam_size": decode.beam_size,
        "length_penalty": decode.length_penalty,
        "patience": patience,
        "identical": identical,
        "identical_fraction": identical / len(expected),
    }
