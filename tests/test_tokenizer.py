from pathlib import Path

import pytest
import sentencepiece as spm

from nmt.files import read_lines, sha256_file, write_lines
from nmt.tokenizer import (
    BOS_ID,
    EOS_ID,
    PAD_ID,
    UNK_ID,
    Tokenizer,
    TokenizerConfig,
    TokenizerSweepConfig,
    run_tokenizer_sweep,
    tokenization_stats,
    train_tokenizer,
)

ROUND_TRIP = [
    "İstanbul'da Iğdır çok güzel bir şehir .",
    "öğrenciler üç gün önce Ümit'le görüştü",
    'The students met "Umit" in Istanbul , 25% of a nice city ?',
    "şehir city",
    "",
]


def test_special_ids_are_fixed(tokenizer: Tokenizer) -> None:
    processor = spm.SentencePieceProcessor(model_file=str(tokenizer.model_path))

    assert (PAD_ID, UNK_ID, BOS_ID, EOS_ID) == (0, 1, 2, 3)
    assert [processor.id_to_piece(i) for i in range(4)] == ["<pad>", "<unk>", "<s>", "</s>"]
    assert tokenizer.vocab_size == 90


def test_round_trip_restores_the_text(tokenizer: Tokenizer) -> None:
    encoded = tokenizer.encode(ROUND_TRIP)

    assert tokenizer.decode(encoded) == ROUND_TRIP
    assert all(UNK_ID not in ids for ids in encoded)


def test_every_training_line_round_trips(tokenizer: Tokenizer, corpus: list[Path]) -> None:
    lines = [line for path in corpus for line in read_lines(path)]

    assert tokenizer.decode(tokenizer.encode(lines)) == lines


def test_encoding_adds_no_special_tokens(tokenizer: Tokenizer) -> None:
    ids = tokenizer.encode(ROUND_TRIP)

    assert not {PAD_ID, BOS_ID, EOS_ID} & {i for sequence in ids for i in sequence}
    assert ids[-1] == []


def test_decoding_skips_bos_eos_and_padding(tokenizer: Tokenizer) -> None:
    (ids,) = tokenizer.encode(ROUND_TRIP[:1])

    assert tokenizer.decode([[BOS_ID, *ids, EOS_ID, PAD_ID, PAD_ID]]) == ROUND_TRIP[:1]


def test_unseen_characters_become_unknown(tokenizer: Tokenizer) -> None:
    (ids,) = tokenizer.encode(["city € city"])

    assert ids.count(UNK_ID) == 1


def test_compatibility_characters_are_normalized(tokenizer: Tokenizer) -> None:
    assert tokenizer.decode(tokenizer.encode(["city  …"])) == ["city ..."]


def test_empty_batches(tokenizer: Tokenizer) -> None:
    assert tokenizer.encode([]) == []
    assert tokenizer.decode([]) == []


def test_other_special_ids_are_rejected(corpus: list[Path], tmp_path: Path) -> None:
    prefix = tmp_path / "defaults"
    spm.SentencePieceTrainer.train(
        input=[str(path) for path in corpus],
        model_prefix=str(prefix),
        vocab_size=90,
        minloglevel=2,
    )

    with pytest.raises(ValueError, match="special ids"):
        Tokenizer(prefix.with_suffix(".model"))


@pytest.mark.parametrize("model_type", ["bpe", "unigram"])
def test_training_is_deterministic(model_type: str, corpus: list[Path], tmp_path: Path) -> None:
    config = TokenizerConfig(model_type=model_type, vocab_size=90, num_threads=2)
    model = train_tokenizer(config, corpus, tmp_path)
    first = sha256_file(model)

    train_tokenizer(config, corpus, tmp_path)

    assert model == tmp_path / f"{model_type}_90.model"
    assert sha256_file(model) == first


def test_statistics_measure_fertility_unknowns_and_round_trips(tokenizer: Tokenizer) -> None:
    lines = ["city city", "city € ?", "city  city"]

    stats = tokenization_stats(tokenizer, lines)

    pieces = sum(len(ids) for ids in tokenizer.encode(lines))
    assert stats == {
        "words": 7,
        "pieces": pieces,
        "fertility": pieces / 7,
        "unknown_pieces": 1,
        "round_trip_exact_lines": 1,
    }


def test_sweep_reports_one_row_per_tokenizer(corpus: list[Path], tmp_path: Path) -> None:
    data = corpus[0].parent
    for language, path in zip(("tr", "en"), corpus, strict=True):
        write_lines(data / f"valid.{language}", read_lines(path)[:20])
    config = TokenizerSweepConfig(
        data_dir=str(data), out_dir=str(tmp_path), vocab_sizes=[80, 90], num_threads=2
    )

    stats = run_tokenizer_sweep(config)

    rows = stats["tokenizers"]
    assert [row["name"] for row in rows] == ["bpe_80", "bpe_90", "unigram_80", "unigram_90"]
    for row in rows:
        model = tmp_path / f"{row['name']}.model"
        assert row["model_sha256"] == sha256_file(model)
        assert Tokenizer(model).vocab_size == row["vocab_size"]
        assert row["fertility_source"] >= 1 and row["fertility_target"] >= 1
        assert row["unknown_pieces_source"] == row["unknown_pieces_target"] == 0
    assert stats["inputs"]["train.tr"] == sha256_file(corpus[0])
    assert stats["valid_lines"] == 20
    assert stats["git_commit"]
