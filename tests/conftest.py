import random
from collections.abc import Callable
from pathlib import Path

import pytest

from nmt.files import write_lines
from nmt.model import ModelConfig
from nmt.tokenizer import Tokenizer, TokenizerConfig, train_tokenizer
from nmt.toy import ToyConfig, write_toy_task
from nmt.train import OptimizerConfig, TrainConfig, ValidationConfig

TURKISH = [
    "İstanbul'da",
    "Iğdır",
    "çok",
    "güzel",
    "bir",
    "şehir",
    "öğrenciler",
    "üç",
    "gün",
    "önce",
    "Ümit'le",
    "görüştü",
    "hükümet",
    "başbakan",
    "açıklama",
    "yaptı",
    "ekonomi",
    "büyüme",
    "Avrupa",
    "Birliği",
    "müzakereleri",
    "sürecek",
    "dedi",
    ".",
]
ENGLISH = [
    "The",
    "students",
    "met",
    '"Umit"',
    "in",
    "Istanbul",
    "three",
    "days",
    "ago",
    ",",
    "25%",
    "of",
    "a",
    "nice",
    "city",
    "?",
    "government",
    "minister",
    "statement",
    "economy",
    "growth",
    "European",
    "Union",
    "talks",
    "will",
    "continue",
    "he",
    "said",
    ".",
]


def sentences(words: list[str], count: int, seed: int) -> list[str]:
    rng = random.Random(seed)
    return [" ".join(rng.choices(words, k=rng.randint(1, 12))) for _ in range(count)]


@pytest.fixture(scope="session")
def corpus(tmp_path_factory: pytest.TempPathFactory) -> list[Path]:
    directory = tmp_path_factory.mktemp("corpus")
    paths = [directory / "train.tr", directory / "train.en"]
    for seed, (path, words) in enumerate(zip(paths, (TURKISH, ENGLISH), strict=True)):
        write_lines(path, sentences(words, 600, seed))
    return paths


@pytest.fixture(scope="session", params=["bpe", "unigram"])
def tokenizer(
    request: pytest.FixtureRequest, corpus: list[Path], tmp_path_factory: pytest.TempPathFactory
) -> Tokenizer:
    config = TokenizerConfig(model_type=request.param, vocab_size=90, num_threads=2)
    return Tokenizer(train_tokenizer(config, corpus, tmp_path_factory.mktemp(request.param)))


@pytest.fixture(scope="session")
def toy_data(tmp_path_factory: pytest.TempPathFactory) -> Path:
    directory = tmp_path_factory.mktemp("toy")
    toy = ToyConfig(
        out_dir=str(directory),
        vocab_words=20,
        max_words=6,
        train_pairs=2000,
        valid_pairs=40,
        test_pairs=0,
    )
    write_toy_task(toy)
    tokenizer = TokenizerConfig(vocab_size=64, num_threads=2)
    train_tokenizer(tokenizer, [directory / "train.tr", directory / "train.en"], directory)
    return directory


@pytest.fixture
def toy_config(toy_data: Path) -> Callable[..., TrainConfig]:
    """Build a configuration for a model small enough to train in about a second."""

    def build(run_dir: Path, **changes: object) -> TrainConfig:
        settings = {
            "run_dir": str(run_dir),
            "tokenizer": str(toy_data / "bpe_64.model"),
            "train_source": str(toy_data / "train.tr"),
            "train_target": str(toy_data / "train.en"),
            "valid_source": str(toy_data / "valid.tr"),
            "valid_target": str(toy_data / "valid.en"),
            "cache_dir": str(toy_data / "cache"),
            "updates": 30,
            "max_tokens": 128,
            "log_every": 5,
            "model": ModelConfig(
                d_model=32, ffn_dim=64, heads=2, encoder_layers=1, decoder_layers=1, dropout=0.2
            ),
            "optimizer": OptimizerConfig(peak_lr=1e-2, warmup_updates=10),
            "validation": ValidationConfig(every=10, bleu_sentences=10, max_length=12),
            "device": "cpu",
            "precision": "fp32",
            "threads": 1,
            "wandb": "disabled",
        }
        return TrainConfig(**settings | changes)

    return build
