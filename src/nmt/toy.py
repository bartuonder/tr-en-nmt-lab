"""Synthetic translation task: map each word through a fixed dictionary and reverse the order."""

import random
import string
from dataclasses import dataclass
from pathlib import Path

from nmt.cleaning import Pair
from nmt.files import write_lines


@dataclass
class ToyConfig:
    out_dir: str = "data/toy"
    seed: int = 1
    vocab_words: int = 40
    min_words: int = 3
    max_words: int = 10
    train_pairs: int = 20000
    valid_pairs: int = 500
    test_pairs: int = 500


def generate_toy_task(config: ToyConfig) -> dict[str, list[Pair]]:
    if config.vocab_words < 1 or not 1 <= config.min_words <= config.max_words:
        raise ValueError(f"need vocab_words >= 1 and 1 <= min_words <= max_words: {config}")
    rng = random.Random(config.seed)
    words = _random_words(rng, 2 * config.vocab_words)
    sources, targets = words[: config.vocab_words], words[config.vocab_words :]
    mapping = dict(zip(sources, targets, strict=True))

    def sample() -> Pair:
        sentence = rng.choices(sources, k=rng.randint(config.min_words, config.max_words))
        return " ".join(sentence), " ".join(mapping[word] for word in reversed(sentence))

    sizes = {"train": config.train_pairs, "valid": config.valid_pairs, "test": config.test_pairs}
    return {name: [sample() for _ in range(size)] for name, size in sizes.items()}


def write_toy_task(config: ToyConfig) -> None:
    """Write the task with the file names of the prepared data (``.tr`` source, ``.en`` target)."""
    for name, pairs in generate_toy_task(config).items():
        for side, language in enumerate(("tr", "en")):
            path = Path(config.out_dir) / f"{name}.{language}"
            write_lines(path, [pair[side] for pair in pairs])


def _random_words(rng: random.Random, count: int) -> list[str]:
    words: dict[str, None] = {}
    while len(words) < count:
        words["".join(rng.choices(string.ascii_lowercase, k=rng.randint(2, 5)))] = None
    return list(words)
