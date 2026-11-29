from pathlib import Path

import pytest

from nmt.files import read_lines
from nmt.toy import ToyConfig, generate_toy_task, write_toy_task

SMALL = ToyConfig(vocab_words=12, train_pairs=200, valid_pairs=20, test_pairs=10)


def test_splits_have_the_requested_sizes() -> None:
    splits = generate_toy_task(SMALL)

    assert {name: len(pairs) for name, pairs in splits.items()} == {
        "train": 200,
        "valid": 20,
        "test": 10,
    }


def test_target_is_the_reversed_word_by_word_mapping_of_the_source() -> None:
    pairs = [pair for split in generate_toy_task(SMALL).values() for pair in split]
    mapping: dict[str, str] = {}
    for source, target in pairs:
        source_words, target_words = source.split(), target.split()
        assert len(source_words) == len(target_words)
        for word, image in zip(source_words, reversed(target_words), strict=True):
            assert mapping.setdefault(word, image) == image

    assert len(mapping) == SMALL.vocab_words
    assert len(set(mapping.values())) == SMALL.vocab_words
    assert set(mapping).isdisjoint(mapping.values())


def test_sentence_lengths_stay_in_range() -> None:
    config = ToyConfig(min_words=2, max_words=4, train_pairs=500, valid_pairs=0, test_pairs=0)

    lengths = {len(source.split()) for source, _ in generate_toy_task(config)["train"]}

    assert lengths == {2, 3, 4}


def test_generation_depends_only_on_the_config() -> None:
    assert generate_toy_task(SMALL) == generate_toy_task(SMALL)
    assert generate_toy_task(SMALL) != generate_toy_task(
        ToyConfig(seed=2, vocab_words=12, train_pairs=200, valid_pairs=20, test_pairs=10)
    )


def test_generation_is_stable_across_runs() -> None:
    config = ToyConfig(seed=7, vocab_words=5, train_pairs=1, valid_pairs=0, test_pairs=0)

    assert generate_toy_task(config)["train"] == [
        ("ob alb yq jb jb ykbv ob ykbv jb", "bwh pk coe pk bwh bwh qm ooo coe")
    ]


@pytest.mark.parametrize(
    "config",
    [
        ToyConfig(vocab_words=0),
        ToyConfig(min_words=0),
        ToyConfig(min_words=5, max_words=4),
    ],
)
def test_impossible_settings_are_rejected(config: ToyConfig) -> None:
    with pytest.raises(ValueError):
        generate_toy_task(config)


def test_files_use_the_prepared_data_layout(tmp_path: Path) -> None:
    config = ToyConfig(out_dir=str(tmp_path / "toy"), train_pairs=30, valid_pairs=5, test_pairs=5)

    write_toy_task(config)

    splits = generate_toy_task(config)
    for name, pairs in splits.items():
        assert read_lines(tmp_path / "toy" / f"{name}.tr") == [source for source, _ in pairs]
        assert read_lines(tmp_path / "toy" / f"{name}.en") == [target for _, target in pairs]
