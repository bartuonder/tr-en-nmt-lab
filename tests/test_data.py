from pathlib import Path

import numpy as np
import pytest
import torch

from nmt.data import ParallelDataset, TokenCorpus, collate, load_or_encode, load_split
from nmt.files import read_lines, write_lines
from nmt.tokenizer import BOS_ID, EOS_ID, PAD_ID, Tokenizer, TokenizerConfig, train_tokenizer

LINES = ["İstanbul'da çok güzel bir şehir .", "", "öğrenciler görüştü"]


def refuse(*args: object) -> None:
    raise AssertionError("the cache should have been used")


def test_corpus_returns_each_sequence() -> None:
    corpus = TokenCorpus.from_sequences([[5, 6, 7], [], [8]])

    assert len(corpus) == 3
    assert [corpus[i].tolist() for i in range(3)] == [[5, 6, 7], [], [8]]
    assert corpus.lengths.tolist() == [3, 0, 1]


@pytest.mark.parametrize("index", [-1, 2])
def test_corpus_rejects_indices_outside_the_range(index: int) -> None:
    with pytest.raises(IndexError):
        TokenCorpus.from_sequences([[5], [6]])[index]


def test_cache_holds_the_tokenizer_output(tokenizer: Tokenizer, tmp_path: Path) -> None:
    write_lines(tmp_path / "text.tr", LINES)

    corpus = load_or_encode(tmp_path / "text.tr", tokenizer, tmp_path / "cache")

    assert [corpus[i].tolist() for i in range(len(corpus))] == tokenizer.encode(LINES)
    assert [path.suffix for path in (tmp_path / "cache").iterdir()] == [".npz"]


def test_cache_is_reused_while_nothing_changes(
    tokenizer: Tokenizer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_lines(tmp_path / "text.tr", LINES)
    first = load_or_encode(tmp_path / "text.tr", tokenizer, tmp_path / "cache")
    monkeypatch.setattr(tokenizer, "encode", refuse)

    second = load_or_encode(tmp_path / "text.tr", tokenizer, tmp_path / "cache")

    assert np.array_equal(first.ids, second.ids)
    assert np.array_equal(first.offsets, second.offsets)


def test_changed_text_is_encoded_again(tokenizer: Tokenizer, tmp_path: Path) -> None:
    path = tmp_path / "text.tr"
    write_lines(path, LINES)
    load_or_encode(path, tokenizer, tmp_path / "cache")
    write_lines(path, LINES[:1])

    assert len(load_or_encode(path, tokenizer, tmp_path / "cache")) == 1


def test_another_tokenizer_is_not_served_from_the_cache(
    tokenizer: Tokenizer, corpus: list[Path], tmp_path: Path
) -> None:
    config = TokenizerConfig(model_type="bpe", vocab_size=75, num_threads=2)
    other = Tokenizer(train_tokenizer(config, corpus, tmp_path))
    write_lines(tmp_path / "text.tr", LINES)
    load_or_encode(tmp_path / "text.tr", tokenizer, tmp_path / "cache")

    cached = load_or_encode(tmp_path / "text.tr", other, tmp_path / "cache")

    assert [cached[i].tolist() for i in range(len(cached))] == other.encode(LINES)


def test_split_is_loaded_from_aligned_files(
    tokenizer: Tokenizer, corpus: list[Path], tmp_path: Path
) -> None:
    data = corpus[0].parent

    dataset = load_split(data, "train", tokenizer, tmp_path)

    assert len(dataset) == len(read_lines(corpus[0]))
    source, target = dataset[3]
    assert source.tolist() == tokenizer.encode([read_lines(corpus[0])[3]])[0]
    assert target.tolist() == tokenizer.encode([read_lines(corpus[1])[3]])[0]


def test_sides_of_different_length_are_rejected() -> None:
    with pytest.raises(ValueError, match="aligned"):
        ParallelDataset(TokenCorpus.from_sequences([[5]]), TokenCorpus.from_sequences([]))


def test_collate_adds_special_tokens_and_pads() -> None:
    dataset = ParallelDataset(
        TokenCorpus.from_sequences([[10, 11, 12], [13]]),
        TokenCorpus.from_sequences([[20], [21, 22]]),
    )

    batch = collate([dataset[0], dataset[1]])

    assert batch.source.tolist() == [[10, 11, 12, EOS_ID], [13, EOS_ID, PAD_ID, PAD_ID]]
    assert batch.target_input.tolist() == [[BOS_ID, 20, PAD_ID], [BOS_ID, 21, 22]]
    assert batch.target_output.tolist() == [[20, EOS_ID, PAD_ID], [21, 22, EOS_ID]]
    assert {tensor.dtype for tensor in batch} == {torch.long}


def test_dataset_lengths_are_the_unpadded_batch_widths() -> None:
    dataset = ParallelDataset(
        TokenCorpus.from_sequences([[10, 11, 12], []]),
        TokenCorpus.from_sequences([[], [21, 22]]),
    )

    for i in range(len(dataset)):
        batch = collate([dataset[i]])
        assert batch.source.shape == (1, dataset.source_lengths[i])
        assert batch.target_input.shape == (1, dataset.target_lengths[i])
        assert batch.target_output.shape == (1, dataset.target_lengths[i])
