import random
from pathlib import Path

import pytest

from nmt.files import write_lines
from nmt.tokenizer import Tokenizer, TokenizerConfig, train_tokenizer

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
