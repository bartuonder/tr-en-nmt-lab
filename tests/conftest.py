import random
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path

import pytest
import torch
import yaml

from nmt.benchmark_config import BenchmarkConfig, export_path
from nmt.checkpoint import model_checkpoint, save_checkpoint
from nmt.export import export_model
from nmt.files import sha256_file, write_json, write_lines
from nmt.model import ModelConfig, Transformer
from nmt.serving_bundle import ServingConfig, build_bundle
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


@pytest.fixture(scope="session")
def serving_config(tmp_path_factory: pytest.TempPathFactory, corpus: list[Path]) -> ServingConfig:
    """An untrained model, exported and described as the evaluation and export steps leave it."""
    directory = tmp_path_factory.mktemp("serving")
    config = TokenizerConfig(vocab_size=90, num_threads=2)
    tokenizer = Tokenizer(train_tokenizer(config, corpus, directory))
    torch.manual_seed(0)
    shape = ModelConfig(
        vocab_size=tokenizer.vocab_size,
        d_model=32,
        ffn_dim=48,
        heads=4,
        encoder_layers=2,
        decoder_layers=1,
        max_positions=64,
    )
    model = Transformer(shape).eval()
    checkpoint = directory / "best.pt"
    save_checkpoint(
        checkpoint, model_checkpoint(model, tokenizer_sha256=sha256_file(tokenizer.model_path))
    )
    result = {
        "name": "tiny",
        "tokenizer": str(tokenizer.model_path),
        "checkpoint": {"path": str(checkpoint), "sha256": sha256_file(checkpoint)},
        "decode": {"beam_size": 3, "length_penalty": 1.5, "max_length": 12},
        "selection": {"length_penalty": 1.5},
        "training": {"config": {"model": asdict(shape)}},
    }
    write_json(directory / "student.json", result)
    benchmark = {"export_dir": str(directory / "export"), "patience": 2.0}
    (directory / "benchmark.yaml").write_text(yaml.safe_dump(benchmark))
    for quantization in ("float32", "int8_float16"):
        target = export_path(BenchmarkConfig(**benchmark), result, quantization)
        export_model(model, tokenizer, target, quantization)
    return ServingConfig(
        bundles_dir=str(directory / "bundles"),
        compute_type="float32",
        student=str(directory / "student.json"),
        teacher=str(directory / "student.json"),
        benchmark=str(directory / "benchmark.yaml"),
    )


@pytest.fixture(scope="session")
def bundle(serving_config: ServingConfig) -> Path:
    return build_bundle(serving_config, "student")
