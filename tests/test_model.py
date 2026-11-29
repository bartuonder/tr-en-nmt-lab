import math

import pytest
import torch

from nmt.model import (
    ModelConfig,
    Transformer,
    count_parameters,
    parameter_report,
    sinusoidal_positions,
)
from nmt.tokenizer import PAD_ID

TINY = ModelConfig(
    vocab_size=50, d_model=32, ffn_dim=64, heads=4, encoder_layers=2, decoder_layers=2, dropout=0.2
)


def tiny_model(seed: int = 0) -> Transformer:
    torch.manual_seed(seed)
    return Transformer(TINY).eval()


def random_ids(batch: int, length: int, seed: int = 0) -> torch.Tensor:
    # Ids below 4 are special tokens.
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(4, TINY.vocab_size, (batch, length), generator=generator)


def pad_to(ids: torch.Tensor, length: int) -> torch.Tensor:
    return torch.nn.functional.pad(ids, (0, length - ids.size(1)), value=PAD_ID)


def expected_parameters(config: ModelConfig) -> int:
    d, f = config.d_model, config.ffn_dim
    attention = 4 * (d * d + d)
    feed_forward = (d * f + f) + (f * d + d)
    norm = 2 * d
    encoder_layer = attention + feed_forward + 2 * norm
    decoder_layer = 2 * attention + feed_forward + 3 * norm
    return (
        config.vocab_size * d
        + config.encoder_layers * encoder_layer
        + config.decoder_layers * decoder_layer
        + 2 * norm
    )


def test_output_shapes() -> None:
    model = tiny_model()
    source, target = random_ids(3, 7), random_ids(3, 5, seed=1)

    memory, mask = model.encode(source)

    assert memory.shape == (3, 7, TINY.d_model)
    assert mask.shape == (3, 1, 1, 7)
    assert model(source, target).shape == (3, 5, TINY.vocab_size)


@torch.no_grad()
def test_source_padding_does_not_change_the_outputs() -> None:
    model = tiny_model()
    source, target = random_ids(2, 6), random_ids(2, 5, seed=1)

    memory, _ = model.encode(pad_to(source, 11))

    torch.testing.assert_close(memory[:, :6], model.encode(source)[0])
    torch.testing.assert_close(model(pad_to(source, 11), target), model(source, target))


@torch.no_grad()
def test_a_batched_sentence_matches_the_sentence_alone() -> None:
    model = tiny_model()
    short_source, long_source = random_ids(1, 4), random_ids(1, 9, seed=1)
    short_target, long_target = random_ids(1, 3, seed=2), random_ids(1, 8, seed=3)
    source = torch.cat([pad_to(short_source, 9), long_source])
    target = torch.cat([pad_to(short_target, 8), long_target])

    logits = model(source, target)

    torch.testing.assert_close(logits[:1, :3], model(short_source, short_target))
    torch.testing.assert_close(logits[1:], model(long_source, long_target))


@torch.no_grad()
def test_target_padding_does_not_change_earlier_positions() -> None:
    model = tiny_model()
    source, target = random_ids(2, 6), random_ids(2, 5, seed=1)

    padded = model(source, pad_to(target, 9))

    torch.testing.assert_close(padded[:, :5], model(source, target))


@pytest.mark.parametrize("changed", [0, 3, 7])
@torch.no_grad()
def test_decoder_is_causal(changed: int) -> None:
    model = tiny_model()
    source, target = random_ids(2, 6), random_ids(2, 8, seed=1)
    other = target.clone()
    other[:, changed] = (other[:, changed] - 3) % (TINY.vocab_size - 4) + 4
    assert (other[:, changed] != target[:, changed]).all()

    before, after = model(source, target), model(source, other)

    torch.testing.assert_close(after[:, :changed], before[:, :changed])
    assert not torch.allclose(after[:, changed:], before[:, changed:])


@torch.no_grad()
def test_source_content_and_order_matter() -> None:
    model = tiny_model()
    source, target = random_ids(1, 6), random_ids(1, 4, seed=1)

    assert not torch.allclose(model(source.flip(1), target), model(source, target))


def test_gradients_reach_every_parameter() -> None:
    model = tiny_model().train()

    model(random_ids(2, 6), random_ids(2, 5, seed=1)).logsumexp(-1).sum().backward()

    missing = [name for name, p in model.named_parameters() if p.grad is None or not p.grad.any()]
    assert missing == []


def test_dropout_is_active_only_in_training() -> None:
    model = tiny_model()
    source, target = random_ids(2, 6), random_ids(2, 5, seed=1)

    assert torch.equal(model(source, target), model(source, target))
    model.train()
    assert not torch.equal(model(source, target), model(source, target))


def test_embeddings_are_shared_with_the_output_projection() -> None:
    model = tiny_model()
    source, target = random_ids(1, 6), random_ids(1, 4, seed=1)
    before = model(source, target)

    with torch.no_grad():
        model.embedding.weight[49] *= 3

    # Token 49 occurs in neither input, so only its output logit may change.
    assert 49 not in source and 49 not in target
    after = model(source, target)
    torch.testing.assert_close(after[..., :49], before[..., :49])
    torch.testing.assert_close(after[..., 49], 3 * before[..., 49])


def test_positions_follow_the_sinusoidal_formula() -> None:
    table = sinusoidal_positions(20, 8)

    for position, i in [(0, 0), (1, 0), (7, 1), (19, 3)]:
        angle = position / 10000 ** (2 * i / 8)
        assert table[position, 2 * i].item() == pytest.approx(math.sin(angle), abs=1e-6)
        assert table[position, 2 * i + 1].item() == pytest.approx(math.cos(angle), abs=1e-6)


def test_positions_are_not_saved_with_the_weights() -> None:
    assert not any("position" in name for name in tiny_model().state_dict())


def test_sequences_longer_than_the_position_table_are_rejected() -> None:
    model = Transformer(ModelConfig(vocab_size=10, d_model=8, heads=2, max_positions=4))

    with pytest.raises(ValueError, match="max_positions"):
        model.encode(torch.full((1, 5), 4))


@pytest.mark.parametrize("changes", [{"d_model": 30}, {"d_model": 33, "heads": 3}])
def test_impossible_sizes_are_rejected(changes: dict[str, int]) -> None:
    with pytest.raises(ValueError):
        Transformer(ModelConfig(**{"vocab_size": 10, "heads": 4} | changes))


@pytest.mark.parametrize(
    "config",
    [
        TINY,
        ModelConfig(vocab_size=8000),
        ModelConfig(vocab_size=100, d_model=16, heads=2, encoder_layers=3, decoder_layers=1),
    ],
)
def test_parameter_count_matches_the_formula(config: ModelConfig) -> None:
    model = Transformer(config)

    assert count_parameters(model) == expected_parameters(config)
    report = parameter_report(model)
    assert sum(report.values()) == 2 * expected_parameters(config)
    assert report["total"] == expected_parameters(config)
    assert report["embedding"] == config.vocab_size * config.d_model


def test_default_recipe_size() -> None:
    assert count_parameters(Transformer(ModelConfig(vocab_size=8000))) == 35_641_344
