import pytest
import torch

from nmt.model import ModelConfig, Transformer
from nmt.tokenizer import BOS_ID, PAD_ID

CONFIG = ModelConfig(
    vocab_size=60, d_model=64, ffn_dim=128, heads=4, encoder_layers=3, decoder_layers=3
)


def model_for(seed: int = 0) -> Transformer:
    torch.manual_seed(seed)
    return Transformer(CONFIG).eval()


def inputs(seed: int, batch: int = 4, source: int = 11, target: int = 25) -> tuple:
    generator = torch.Generator().manual_seed(seed)
    source_ids = torch.randint(4, CONFIG.vocab_size, (batch, source), generator=generator)
    for row in range(1, batch):
        source_ids[row, source - row :] = PAD_ID
    target_ids = torch.randint(4, CONFIG.vocab_size, (batch, target), generator=generator)
    target_ids[:, 0] = BOS_ID
    return source_ids, target_ids


def step_through(model: Transformer, state: object, target: torch.Tensor) -> torch.Tensor:
    steps = [model.decode_step(target[:, i], state) for i in range(target.size(1))]
    return torch.stack(steps, dim=1)


@pytest.mark.parametrize("seed", [0, 1, 2])
@torch.no_grad()
def test_incremental_logits_equal_full_forward_logits(seed: int) -> None:
    model = model_for(seed)
    source, target = inputs(seed)
    assert (source == PAD_ID).any()

    state = model.start_decoding(*model.encode(source))
    incremental = step_through(model, state, target)

    torch.testing.assert_close(incremental, model(source, target), rtol=0, atol=1e-4)


@torch.no_grad()
def test_self_attention_cache_grows_and_memory_cache_does_not() -> None:
    model = model_for()
    source, target = inputs(0)
    calls = []
    for layer in model.decoder:
        layer.cross_attention.key.register_forward_hook(lambda *args: calls.append(1))

    state = model.start_decoding(*model.encode(source))
    memory_keys = [layer.memory_key for layer in state.layers]
    step_through(model, state, target[:, :5])

    assert state.length == 5
    assert len(calls) == CONFIG.decoder_layers
    for layer, memory_key in zip(state.layers, memory_keys, strict=True):
        assert layer.key.shape == layer.value.shape == (4, 4, 5, 16)
        assert layer.memory_key is memory_key


@torch.no_grad()
def test_selected_rows_continue_their_own_prefixes() -> None:
    model = model_for()
    source, target = inputs(0)
    state = model.start_decoding(*model.encode(source))
    step_through(model, state, target[:, :6])
    # Drop one row, duplicate another and reorder: what beam search does.
    rows = torch.tensor([2, 0, 2])

    state.select(rows)
    continued = step_through(model, state, target[rows, 6:])

    expected = model(source[rows], target[rows])[:, 6:]
    torch.testing.assert_close(continued, expected, rtol=0, atol=1e-4)


@torch.no_grad()
def test_prefixes_can_move_between_beams_of_one_sentence() -> None:
    model = model_for()
    source, target = inputs(0, batch=2)
    source = source.repeat_interleave(2, dim=0)
    target = inputs(1, batch=4)[1]
    state = model.start_decoding(*model.encode(source))
    step_through(model, state, target[:, :4])
    rows = torch.tensor([1, 1, 3, 2])

    state.select(rows, memory=False)
    continued = step_through(model, state, target[:, 4:])

    prefixed = torch.cat([target[rows, :4], target[:, 4:]], dim=1)
    expected = model(source, prefixed)[:, 4:]
    torch.testing.assert_close(continued, expected, rtol=0, atol=1e-4)


@torch.no_grad()
def test_decoding_past_the_position_table_is_rejected() -> None:
    model = Transformer(ModelConfig(vocab_size=10, d_model=8, heads=2, max_positions=3)).eval()
    state = model.start_decoding(*model.encode(torch.tensor([[4, 3]])))
    token = torch.tensor([BOS_ID])
    for _ in range(3):
        model.decode_step(token, state)

    with pytest.raises(ValueError, match="max_positions"):
        model.decode_step(token, state)
