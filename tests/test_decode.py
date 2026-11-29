import itertools

import pytest
import torch

from nmt.decode import DecodeConfig, Hypothesis, beam_search
from nmt.model import ModelConfig, Transformer
from nmt.tokenizer import BOS_ID, EOS_ID, PAD_ID

VOCAB = 14


def model_for(seed: int, vocab: int = VOCAB) -> Transformer:
    torch.manual_seed(seed)
    config = ModelConfig(
        vocab_size=vocab, d_model=32, ffn_dim=64, heads=4, encoder_layers=2, decoder_layers=2
    )
    model = Transformer(config).eval()
    # At initialization the residual path dominates and the model mostly repeats its input.
    # Larger layer weights give varied outputs that sometimes end early.
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, torch.nn.Linear):
                module.weight *= 3
    return model


def sources(seed: int, batch: int = 6, longest: int = 7, vocab: int = VOCAB) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    ids = torch.full((batch, longest), PAD_ID)
    for row in range(batch):
        length = int(torch.randint(1, longest, (1,), generator=generator))
        ids[row, :length] = torch.randint(4, vocab, (length,), generator=generator)
        ids[row, length] = EOS_ID
    return ids


@torch.no_grad()
def next_log_probs(model: Transformer, source: torch.Tensor, prefix: list[int]) -> torch.Tensor:
    logits = model(source, torch.tensor([[BOS_ID, *prefix]]))[0, -1]
    log_probs = logits.log_softmax(-1)
    log_probs[[PAD_ID, BOS_ID]] = -torch.inf
    return log_probs


def sequence_log_prob(model: Transformer, source: torch.Tensor, hypothesis: Hypothesis) -> float:
    tokens = hypothesis.tokens + [EOS_ID] * hypothesis.finished
    return sum(
        next_log_probs(model, source, tokens[:i])[token].item() for i, token in enumerate(tokens)
    )


def greedy_by_recomputation(model: Transformer, source: torch.Tensor, max_length: int) -> tuple:
    tokens: list[int] = []
    for _ in range(max_length):
        token = int(next_log_probs(model, source, tokens).argmax())
        if token == EOS_ID:
            return tokens, True
        tokens.append(token)
    return tokens, False


def greedy(max_length: int = 12) -> DecodeConfig:
    return DecodeConfig(beam_size=1, max_length=max_length)


@pytest.mark.parametrize("length_penalty", [0.0, 1.0])
def test_beam_of_one_equals_greedy_by_full_recomputation(length_penalty: float) -> None:
    config = DecodeConfig(beam_size=1, length_penalty=length_penalty, max_length=12)
    endings = set()
    for seed in range(6):
        model, source = model_for(seed), sources(seed)

        results = beam_search(model, source, config)

        for row, result in enumerate(results):
            expected = greedy_by_recomputation(model, source[row : row + 1], config.max_length)
            assert (result.tokens, result.finished) == expected
            endings.add(result.finished)
    # The comparison must cover both finished and truncated outputs.
    assert endings == {True, False}


@pytest.mark.parametrize("beam_size", [1, 4])
@pytest.mark.parametrize("length_penalty", [0.0, 0.6, 1.5])
def test_reported_scores_match_a_recomputation(beam_size: int, length_penalty: float) -> None:
    config = DecodeConfig(beam_size=beam_size, length_penalty=length_penalty, max_length=10)
    model, source = model_for(1), sources(1)

    for row, result in enumerate(beam_search(model, source, config)):
        expected = sequence_log_prob(model, source[row : row + 1], result)
        length = len(result.tokens) + result.finished
        assert result.log_prob == pytest.approx(expected, abs=1e-4)
        assert result.score == pytest.approx(expected / length**length_penalty, abs=1e-4)


# Not a theorem: a beam can prune the greedy path. It must hold on these fixed models.
@pytest.mark.parametrize("seed", range(8))
def test_beam_search_scores_at_least_as_high_as_greedy(seed: int) -> None:
    model, source = model_for(seed), sources(seed)

    one = beam_search(model, source, DecodeConfig(beam_size=1, length_penalty=0, max_length=12))
    five = beam_search(model, source, DecodeConfig(beam_size=5, length_penalty=0, max_length=12))

    for narrow, wide in zip(one, five, strict=True):
        assert wide.log_prob >= narrow.log_prob - 1e-4


def test_beam_search_improves_on_greedy_somewhere() -> None:
    gains = []
    for seed in range(8):
        model, source = model_for(seed), sources(seed)
        one = beam_search(model, source, DecodeConfig(beam_size=1, length_penalty=0, max_length=12))
        five = beam_search(
            model, source, DecodeConfig(beam_size=5, length_penalty=0, max_length=12)
        )
        gains += [b.log_prob - a.log_prob for a, b in zip(one, five, strict=True)]

    assert max(gains) > 0.1


@pytest.mark.parametrize("length_penalty", [0.0, 1.0, 2.0])
@pytest.mark.parametrize("seed", range(3))
def test_a_wide_beam_finds_the_best_sequence_of_all(seed: int, length_penalty: float) -> None:
    vocab, max_length = 6, 3
    model, source = model_for(seed, vocab), sources(seed, batch=3, longest=4, vocab=vocab)
    continuing = [token for token in range(vocab) if token not in (PAD_ID, BOS_ID, EOS_ID)]
    candidates = [
        Hypothesis(list(tokens), True, 0.0, 0.0)
        for length in range(max_length)
        for tokens in itertools.product(continuing, repeat=length)
    ] + [
        Hypothesis(list(tokens), False, 0.0, 0.0)
        for tokens in itertools.product(continuing, repeat=max_length)
    ]
    config = DecodeConfig(beam_size=64, length_penalty=length_penalty, max_length=max_length)
    # The beam is wider than the number of sequences, so nothing is pruned.
    results = beam_search(model, source, config)

    for row, result in enumerate(results):
        best = max(
            sequence_log_prob(model, source[row : row + 1], c)
            / (len(c.tokens) + c.finished) ** length_penalty
            for c in candidates
        )
        assert result.score == pytest.approx(best, abs=1e-4)


@pytest.mark.parametrize("beam_size", [1, 3])
def test_batched_search_equals_searching_one_sentence_at_a_time(beam_size: int) -> None:
    config = DecodeConfig(beam_size=beam_size, length_penalty=1.0, max_length=12)
    lengths = []
    for seed in range(4):
        model, source = model_for(seed), sources(seed)

        together = beam_search(model, source, config)

        for row, result in enumerate(together):
            (alone,) = beam_search(model, source[row : row + 1], config)
            assert (alone.tokens, alone.finished) == (result.tokens, result.finished)
            assert alone.log_prob == pytest.approx(result.log_prob, abs=1e-4)
            lengths.append(len(result.tokens))
    # Sentences must finish at different steps, so that the batch shrinks during the search.
    assert len(set(lengths)) > 2


@pytest.mark.parametrize("beam_size", [1, 5])
def test_outputs_contain_no_special_tokens_and_respect_the_limit(beam_size: int) -> None:
    config = DecodeConfig(beam_size=beam_size, max_length=6)
    for seed in range(4):
        for result in beam_search(model_for(seed), sources(seed), config):
            assert not {PAD_ID, BOS_ID, EOS_ID} & set(result.tokens)
            assert len(result.tokens) + result.finished <= config.max_length


def test_search_disables_dropout_and_restores_the_mode() -> None:
    model, source = model_for(0), sources(0)
    expected = beam_search(model, source, greedy())
    model.train()

    assert beam_search(model, source, greedy()) == expected
    assert model.training


@pytest.mark.parametrize(
    "config",
    [DecodeConfig(beam_size=0), DecodeConfig(max_length=0), DecodeConfig(length_penalty=-1)],
)
def test_invalid_settings_are_rejected(config: DecodeConfig) -> None:
    with pytest.raises(ValueError):
        beam_search(model_for(0), sources(0), config)
