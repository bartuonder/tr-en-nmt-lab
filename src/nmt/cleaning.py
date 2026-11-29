"""Filtering of training pairs. Validation and test data are never filtered."""

from collections.abc import Iterable
from dataclasses import dataclass

Pair = tuple[str, str]


@dataclass
class CleaningConfig:
    max_words: int = 100
    min_ratio: float = 0.4
    max_ratio: float = 2.5


def clean_pairs(pairs: Iterable[Pair], config: CleaningConfig) -> tuple[list[Pair], dict[str, int]]:
    """Strip both sides and drop bad pairs, counting each under the first rule it breaks.

    Lengths are whitespace words and the ratio is source over target.
    """
    kept: list[Pair] = []
    removed = {"empty": 0, "duplicate": 0, "length_ratio": 0, "too_long": 0}
    seen: set[Pair] = set()
    for source, target in pairs:
        pair = (source.strip(), target.strip())
        reason = _rejection(pair, seen, config)
        if reason is None:
            kept.append(pair)
        else:
            removed[reason] += 1
        seen.add(pair)
    return kept, removed


def count_pairs(pairs: Iterable[Pair]) -> dict[str, int]:
    counts = {"pairs": 0, "source_words": 0, "target_words": 0}
    for source, target in pairs:
        counts["pairs"] += 1
        counts["source_words"] += len(source.split())
        counts["target_words"] += len(target.split())
    return counts


def _rejection(pair: Pair, seen: set[Pair], config: CleaningConfig) -> str | None:
    source, target = pair
    if not source or not target:
        return "empty"
    if pair in seen:
        return "duplicate"
    source_words, target_words = len(source.split()), len(target.split())
    if not config.min_ratio <= source_words / target_words <= config.max_ratio:
        return "length_ratio"
    if max(source_words, target_words) > config.max_words:
        return "too_long"
    return None
