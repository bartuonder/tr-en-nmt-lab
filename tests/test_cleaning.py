import random

import pytest

from nmt.cleaning import CleaningConfig, clean_pairs, count_pairs


def words(count: int, word: str = "w") -> str:
    return " ".join([word] * count)


def test_sides_are_stripped_and_order_is_kept() -> None:
    kept, _ = clean_pairs([("  bir  ", "one\t"), ("iki", " two ")], CleaningConfig())

    assert kept == [("bir", "one"), ("iki", "two")]


@pytest.mark.parametrize("pair", [("", "one"), ("bir", ""), ("  \t ", "one"), ("", "")])
def test_pairs_with_an_empty_side_are_dropped(pair: tuple[str, str]) -> None:
    kept, removed = clean_pairs([pair], CleaningConfig())

    assert kept == []
    assert removed["empty"] == 1


def test_only_exact_duplicate_pairs_are_dropped_after_stripping() -> None:
    pairs = [("bir", "one"), (" bir", "one "), ("bir", "One"), ("bir", "a"), ("iki", "one")]

    kept, removed = clean_pairs(pairs, CleaningConfig())

    assert kept == [("bir", "one"), ("bir", "One"), ("bir", "a"), ("iki", "one")]
    assert removed["duplicate"] == 1


@pytest.mark.parametrize(
    ("source", "target", "keep"),
    [(2, 5, True), (5, 2, True), (1, 3, False), (3, 1, False), (39, 100, False), (51, 20, False)],
)
def test_length_ratio_bounds_are_inclusive(source: int, target: int, keep: bool) -> None:
    kept, removed = clean_pairs([(words(source), words(target))], CleaningConfig())

    assert len(kept) == int(keep)
    assert removed["length_ratio"] == int(not keep)


@pytest.mark.parametrize(
    ("source", "target", "keep"), [(100, 100, True), (101, 100, False), (100, 101, False)]
)
def test_maximum_length_applies_to_both_sides(source: int, target: int, keep: bool) -> None:
    kept, removed = clean_pairs([(words(source), words(target))], CleaningConfig())

    assert len(kept) == int(keep)
    assert removed["too_long"] == int(not keep)


def test_thresholds_come_from_the_config() -> None:
    config = CleaningConfig(max_words=3, min_ratio=1.0, max_ratio=1.0)
    pairs = [("a b c", "d e f"), ("a b", "c"), ("a b c d", "e f g h")]

    kept, removed = clean_pairs(pairs, config)

    assert kept == [("a b c", "d e f")]
    assert removed == {"empty": 0, "duplicate": 0, "length_ratio": 1, "too_long": 1}


def test_each_pair_is_counted_under_the_first_rule_it_breaks() -> None:
    long_and_skewed = (words(400), words(101))

    _, removed = clean_pairs([long_and_skewed, long_and_skewed], CleaningConfig())

    assert removed == {"empty": 0, "duplicate": 1, "length_ratio": 1, "too_long": 0}


def test_every_pair_is_either_kept_or_counted() -> None:
    rng = random.Random(0)
    pairs = [(words(rng.randrange(0, 130)), words(rng.randrange(0, 130))) for _ in range(2000)]

    kept, removed = clean_pairs(pairs, CleaningConfig())

    assert len(kept) + sum(removed.values()) == len(pairs)
    assert all(removed.values())


def test_count_pairs_counts_whitespace_words() -> None:
    counts = count_pairs([("bir  iki", "one"), ("üç", "three four five")])

    assert counts == {"pairs": 2, "source_words": 3, "target_words": 4}
