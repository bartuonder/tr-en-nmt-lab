"""Cached token ids, the parallel dataset, padding and token-budget batching."""

import hashlib
import itertools
from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

from nmt.files import atomic_path, read_lines, sha256_file
from nmt.tokenizer import BOS_ID, EOS_ID, PAD_ID, Tokenizer

Example = tuple[np.ndarray, np.ndarray]


class TokenCorpus:
    """Piece ids of every line of a file, stored as one flat array."""

    def __init__(self, ids: np.ndarray, offsets: np.ndarray) -> None:
        self.ids = ids
        self.offsets = offsets

    @classmethod
    def from_sequences(cls, sequences: Sequence[Sequence[int]]) -> "TokenCorpus":
        offsets = np.zeros(len(sequences) + 1, dtype=np.int64)
        np.cumsum([len(sequence) for sequence in sequences], out=offsets[1:])
        flat = itertools.chain.from_iterable(sequences)
        return cls(np.fromiter(flat, dtype=np.int32, count=offsets[-1]), offsets)

    @property
    def lengths(self) -> np.ndarray:
        return np.diff(self.offsets)

    def __len__(self) -> int:
        return len(self.offsets) - 1

    def __getitem__(self, index: int) -> np.ndarray:
        if not 0 <= index < len(self):
            raise IndexError(index)
        return self.ids[self.offsets[index] : self.offsets[index + 1]]


def load_or_encode(text_path: Path, tokenizer: Tokenizer, cache_dir: Path) -> TokenCorpus:
    """Encode a file once and reuse the result while its text and the model are unchanged."""
    fingerprint = sha256_file(tokenizer.model_path) + sha256_file(text_path)
    key = hashlib.sha256(fingerprint.encode()).hexdigest()[:16]
    cache_path = cache_dir / f"{text_path.name}.{key}.npz"
    if not cache_path.exists():
        corpus = TokenCorpus.from_sequences(tokenizer.encode(read_lines(text_path)))
        # Several ranks may build the cache at once, so it must appear atomically.
        with atomic_path(cache_path) as temporary:
            np.savez(temporary, ids=corpus.ids, offsets=corpus.offsets)
    with np.load(cache_path) as stored:
        return TokenCorpus(stored["ids"], stored["offsets"])


class ParallelDataset(Dataset[Example]):
    """Aligned source and target ids. Lengths include the special token added by ``collate``."""

    def __init__(self, source: TokenCorpus, target: TokenCorpus) -> None:
        if len(source) != len(target):
            raise ValueError(f"sides are not aligned: {len(source)} and {len(target)} lines")
        self.source = source
        self.target = target
        self.source_lengths = source.lengths + 1
        self.target_lengths = target.lengths + 1

    def __len__(self) -> int:
        return len(self.source)

    def __getitem__(self, index: int) -> Example:
        return self.source[index], self.target[index]


def load_split(
    data_dir: Path, split: str, tokenizer: Tokenizer, cache_dir: Path
) -> ParallelDataset:
    source, target = (
        load_or_encode(data_dir / f"{split}.{language}", tokenizer, cache_dir)
        for language in ("tr", "en")
    )
    return ParallelDataset(source, target)


class Batch(NamedTuple):
    source: torch.Tensor
    target_input: torch.Tensor
    target_output: torch.Tensor


def collate(examples: Sequence[Example]) -> Batch:
    """Pad ``source EOS``, ``BOS target`` and ``target EOS`` to the longest of the batch."""
    return Batch(
        source=_pad([np.append(source, EOS_ID) for source, _ in examples]),
        target_input=_pad([np.insert(target, 0, BOS_ID) for _, target in examples]),
        target_output=_pad([np.append(target, EOS_ID) for _, target in examples]),
    )


def make_batches(
    source_lengths: np.ndarray,
    target_lengths: np.ndarray,
    max_tokens: int,
    *,
    seed: int,
    epoch: int,
    rank: int = 0,
    world_size: int = 1,
) -> list[list[int]]:
    """Return one rank's batches of sentence indices for an epoch.

    Sentences of similar length share a batch, each padded side holds at most ``max_tokens``,
    and all ranks get equally many batches. The result depends only on the arguments.
    """
    if not 0 <= rank < world_size:
        raise ValueError(f"rank {rank} is not in a world of size {world_size}")
    if len(source_lengths) != len(target_lengths):
        raise ValueError(f"lengths differ: {len(source_lengths)} and {len(target_lengths)}")
    longer_side = np.maximum(source_lengths, target_lengths)
    too_long = np.flatnonzero(longer_side > max_tokens)
    if too_long.size:
        index = too_long[0]
        raise ValueError(
            f"sentence {index} has {longer_side[index]} tokens, more than max_tokens={max_tokens}"
        )

    rng = np.random.default_rng((seed, epoch))
    shuffled = rng.permutation(len(source_lengths))
    # lexsort is stable and its last key is primary, so equal lengths stay shuffled.
    order = shuffled[np.lexsort((target_lengths[shuffled], source_lengths[shuffled]))]
    batches = _pack(order, longer_side, max_tokens)
    _split_to_multiple(batches, world_size)
    return [batches[i] for i in rng.permutation(len(batches))][rank::world_size]


def _pack(order: np.ndarray, lengths: np.ndarray, max_tokens: int) -> list[list[int]]:
    batches: list[list[int]] = []
    batch: list[int] = []
    widest = 0
    for index, length in zip(order.tolist(), lengths[order].tolist(), strict=True):
        if batch and (len(batch) + 1) * max(widest, length) > max_tokens:
            batches.append(batch)
            batch, widest = [], 0
        batch.append(index)
        widest = max(widest, length)
    if batch:
        batches.append(batch)
    return batches


def _split_to_multiple(batches: list[list[int]], divisor: int) -> None:
    """Halve the largest batches until their number divides evenly between the ranks."""
    while len(batches) % divisor:
        largest = max(range(len(batches)), key=lambda i: len(batches[i]))
        batch = batches[largest]
        if len(batch) < 2:
            raise ValueError(f"too few sentences to give {divisor} ranks equally many batches")
        middle = len(batch) // 2
        batches[largest : largest + 1] = [batch[:middle], batch[middle:]]


def _pad(sequences: list[np.ndarray]) -> torch.Tensor:
    tensors = [torch.as_tensor(sequence, dtype=torch.long) for sequence in sequences]
    return pad_sequence(tensors, batch_first=True, padding_value=PAD_ID)
