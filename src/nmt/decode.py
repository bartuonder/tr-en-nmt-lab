"""Batched beam search using the decoder cache. A beam size of one is greedy decoding."""

import math
from dataclasses import dataclass

import torch
from torch import Tensor

from nmt.model import Transformer
from nmt.tokenizer import BOS_ID, EOS_ID, PAD_ID


@dataclass
class DecodeConfig:
    beam_size: int = 5
    length_penalty: float = 1.0
    max_length: int = 256


@dataclass
class Hypothesis:
    tokens: list[int]
    # False when the length limit cut the output before an end token.
    finished: bool
    log_prob: float
    # log_prob / length ** length_penalty, where the length counts the end token.
    score: float


def beam_search(model: Transformer, source: Tensor, config: DecodeConfig) -> list[Hypothesis]:
    """Return the best hypothesis for each row of ``source``, without BOS and EOS ids."""
    if config.beam_size < 1 or config.max_length < 1 or config.length_penalty < 0:
        raise ValueError(f"need beam_size >= 1, max_length >= 1, length_penalty >= 0: {config}")
    was_training = model.training
    model.eval()
    try:
        with torch.inference_mode():
            return _search(model, source, config)
    finally:
        model.train(was_training)


def _search(model: Transformer, source: Tensor, config: DecodeConfig) -> list[Hypothesis]:
    beam, device = config.beam_size, source.device
    # Sentences still being searched; each owns ``beam`` consecutive rows.
    active = list(range(source.size(0)))
    finished: list[list[Hypothesis]] = [[] for _ in active]
    memory, memory_mask = model.encode(source)
    state = model.start_decoding(
        memory.repeat_interleave(beam, dim=0), memory_mask.repeat_interleave(beam, dim=0)
    )
    tokens = torch.full((len(active) * beam,), BOS_ID, device=device)
    prefixes: list[list[int]] = [[] for _ in range(len(active) * beam)]
    # Only the first beam is live at the start, or all beams would pick the same tokens.
    scores = torch.full((len(active), beam), -math.inf, device=device)
    scores[:, 0] = 0

    for length in range(1, config.max_length + 1):
        log_probs = model.decode_step(tokens, state).float().log_softmax(dim=-1)
        log_probs[:, [PAD_ID, BOS_ID]] = -math.inf
        vocabulary = log_probs.size(-1)
        totals = (scores.view(-1, 1) + log_probs).view(len(active), -1)
        # Each beam can end only once, so 2 * beam candidates hold enough continuations.
        top_scores, top = totals.topk(2 * beam, dim=1)

        rows: list[int] = []
        next_tokens: list[int] = []
        next_scores: list[list[float]] = []
        remaining: list[int] = []
        candidates = zip(active, top_scores.tolist(), top.tolist(), strict=True)
        for position, (sentence, values, indices) in enumerate(candidates):
            continuations: list[tuple[int, int, float]] = []
            for rank, (value, index) in enumerate(zip(values, indices, strict=True)):
                row, token = position * beam + index // vocabulary, index % vocabulary
                if token != EOS_ID:
                    if len(continuations) < beam:
                        continuations.append((row, token, value))
                elif rank < beam and value > -math.inf:
                    ended = _hypothesis(prefixes[row], True, value, length, config)
                    finished[sentence].append(ended)
            finished[sentence] = sorted(finished[sentence], key=_score, reverse=True)[:beam]
            if _is_done(finished[sentence], continuations[0][2], length, config):
                continue
            if length == config.max_length:
                finished[sentence] += [
                    _hypothesis([*prefixes[row], token], False, value, length, config)
                    for row, token, value in continuations
                    if value > -math.inf
                ]
                continue
            remaining.append(sentence)
            rows += [row for row, _, _ in continuations]
            next_tokens += [token for _, token, _ in continuations]
            next_scores.append([value for _, _, value in continuations])

        if not remaining:
            break
        # Cross-attention caches only need reordering when sentences leave the batch.
        state.select(torch.tensor(rows, device=device), memory=len(remaining) < len(active))
        prefixes = [[*prefixes[row], token] for row, token in zip(rows, next_tokens, strict=True)]
        tokens = torch.tensor(next_tokens, device=device)
        scores = torch.tensor(next_scores, device=device)
        active = remaining

    return [max(hypotheses, key=_score) for hypotheses in finished]


def _hypothesis(
    tokens: list[int], ended: bool, log_prob: float, length: int, config: DecodeConfig
) -> Hypothesis:
    return Hypothesis(list(tokens), ended, log_prob, log_prob / length**config.length_penalty)


def _score(hypothesis: Hypothesis) -> float:
    return hypothesis.score


def _is_done(
    finished: list[Hypothesis], best_open: float, length: int, config: DecodeConfig
) -> bool:
    """Stop once the beam is full and no open prefix can beat its worst member at this length."""
    if len(finished) < config.beam_size:
        return False
    return finished[-1].score >= best_open / length**config.length_penalty
