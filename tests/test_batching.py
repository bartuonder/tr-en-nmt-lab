import itertools

import numpy as np
import pytest
from torch.utils.data import DataLoader

from nmt.data import ParallelDataset, TokenCorpus, collate, make_batches

MAX_TOKENS = 256
WORLD_SIZES = [1, 2, 3, 4, 7]
SEEDS = [0, 1, 2]


def random_dataset(size: int, seed: int, longest: int = 60) -> ParallelDataset:
    rng = np.random.default_rng(seed)
    source = rng.integers(0, longest, size)
    # Correlated like real sentence pairs, but not equal.
    target = np.clip(source + rng.integers(-8, 9, size), 0, longest)
    return ParallelDataset(
        *(
            TokenCorpus.from_sequences([[5] * length for length in lengths.tolist()])
            for lengths in (source, target)
        )
    )


def batches_for(dataset: ParallelDataset, max_tokens: int = MAX_TOKENS, **kwargs: int) -> list:
    options = {"seed": 1, "epoch": 0} | kwargs
    return make_batches(dataset.source_lengths, dataset.target_lengths, max_tokens, **options)


def all_ranks(dataset: ParallelDataset, world_size: int, **kwargs: int) -> list[list]:
    return [
        batches_for(dataset, rank=rank, world_size=world_size, **kwargs)
        for rank in range(world_size)
    ]


@pytest.mark.parametrize("world_size", WORLD_SIZES)
@pytest.mark.parametrize("seed", SEEDS)
def test_no_padded_batch_exceeds_the_token_budget(world_size: int, seed: int) -> None:
    dataset = random_dataset(1000, seed)

    for shard in all_ranks(dataset, world_size, seed=seed):
        for indices in shard:
            batch = collate([dataset[i] for i in indices])
            assert all(tensor.numel() <= MAX_TOKENS for tensor in batch)


@pytest.mark.parametrize("world_size", WORLD_SIZES)
@pytest.mark.parametrize("size", [7, 100, 1001])
def test_every_sentence_is_used_exactly_once_per_epoch(world_size: int, size: int) -> None:
    dataset = random_dataset(size, seed=size)

    for epoch in range(3):
        shards = all_ranks(dataset, world_size, epoch=epoch)
        used = sorted(itertools.chain.from_iterable(itertools.chain.from_iterable(shards)))
        assert used == list(range(size))


@pytest.mark.parametrize("world_size", WORLD_SIZES)
@pytest.mark.parametrize("seed", SEEDS)
def test_ranks_get_disjoint_shards_with_equally_many_batches(world_size: int, seed: int) -> None:
    dataset = random_dataset(500, seed)

    shards = all_ranks(dataset, world_size, seed=seed)

    assert len({len(shard) for shard in shards}) == 1
    sentences = [set(itertools.chain.from_iterable(shard)) for shard in shards]
    for first, second in itertools.combinations(sentences, 2):
        assert first.isdisjoint(second)
    assert all(batch for shard in shards for batch in shard)


def test_batches_are_split_when_they_do_not_divide_between_ranks() -> None:
    dataset = random_dataset(10, seed=0, longest=5)

    shards = all_ranks(dataset, world_size=4, max_tokens=1000)

    assert [len(shard) for shard in shards] == [1, 1, 1, 1]
    assert sorted(i for shard in shards for batch in shard for i in batch) == list(range(10))


def test_the_same_seed_and_epoch_give_the_same_order() -> None:
    dataset = random_dataset(1000, seed=0)

    assert batches_for(dataset, seed=3, epoch=5) == batches_for(dataset, seed=3, epoch=5)


@pytest.mark.parametrize("change", [{"seed": 4}, {"epoch": 6}, {"seed": 5, "epoch": 3}])
def test_another_seed_or_epoch_gives_other_batches(change: dict[str, int]) -> None:
    dataset = random_dataset(1000, seed=0)
    reference = batches_for(dataset, seed=3, epoch=5)

    other = batches_for(dataset, **({"seed": 3, "epoch": 5} | change))

    assert other != reference
    # Batch membership changes too, not only the order of the batches.
    assert set(map(frozenset, other)) != set(map(frozenset, reference))


def test_order_is_stable_across_environments() -> None:
    lengths = np.array([3, 9, 4, 8, 3, 9, 4, 8, 5, 5, 2, 7])

    batches = make_batches(lengths, lengths[::-1].copy(), 20, seed=1, epoch=2)

    assert batches == [[4, 2], [7, 3], [6, 9], [8, 11], [1, 5], [10, 0]]


def test_the_budget_can_be_filled_exactly() -> None:
    lengths = np.full(9, 10)

    batches = make_batches(lengths, lengths, 30, seed=0, epoch=0)

    assert sorted(len(batch) for batch in batches) == [3, 3, 3]


def test_the_longer_side_decides_the_batch_size() -> None:
    source, target = np.full(8, 2), np.full(8, 10)

    for first, second in ((source, target), (target, source)):
        batches = make_batches(first, second, 20, seed=0, epoch=0)
        assert [len(batch) for batch in batches] == [2, 2, 2, 2]


def test_batches_mix_lengths_in_random_order() -> None:
    dataset = random_dataset(2000, seed=0)

    widths = [dataset.source_lengths[batch].max() for batch in batches_for(dataset)]

    assert widths != sorted(widths)
    assert widths != sorted(widths, reverse=True)


def test_bucketing_keeps_padding_small() -> None:
    dataset = random_dataset(5000, seed=0)

    batches = batches_for(dataset)

    for lengths in (dataset.source_lengths, dataset.target_lengths):
        padded = sum(len(batch) * lengths[batch].max() for batch in batches)
        assert 1 - lengths.sum() / padded < 0.15


def test_batches_drive_a_data_loader() -> None:
    dataset = random_dataset(200, seed=0)
    batches = batches_for(dataset)

    loaded = list(DataLoader(dataset, batch_sampler=batches[2:], collate_fn=collate))

    assert len(loaded) == len(batches) - 2
    assert loaded[0].source.shape[0] == len(batches[2])


def test_empty_data_gives_no_batches() -> None:
    empty = np.array([], dtype=np.int64)

    assert make_batches(empty, empty, 10, seed=0, epoch=0, rank=1, world_size=2) == []


def test_a_sentence_longer_than_the_budget_is_an_error() -> None:
    with pytest.raises(ValueError, match="sentence 1 has 11 tokens"):
        make_batches(np.array([3, 4]), np.array([3, 11]), 10, seed=0, epoch=0)


def test_fewer_sentences_than_ranks_is_an_error() -> None:
    lengths = np.array([3, 4])

    with pytest.raises(ValueError, match="ranks"):
        make_batches(lengths, lengths, 10, seed=0, epoch=0, world_size=3)


@pytest.mark.parametrize(("rank", "world_size"), [(-1, 1), (1, 1), (2, 2), (0, 0)])
def test_invalid_rank_is_an_error(rank: int, world_size: int) -> None:
    lengths = np.array([3, 4])

    with pytest.raises(ValueError, match="rank"):
        make_batches(lengths, lengths, 10, seed=0, epoch=0, rank=rank, world_size=world_size)


def test_length_arrays_must_match() -> None:
    with pytest.raises(ValueError, match="lengths"):
        make_batches(np.array([3, 4]), np.array([3]), 10, seed=0, epoch=0)
