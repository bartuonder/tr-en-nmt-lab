from pathlib import Path

import pytest
import torch

from nmt.checkpoint import average_checkpoints, load_model, model_checkpoint, save_checkpoint
from nmt.model import ModelConfig, Transformer

CONFIG = ModelConfig(
    vocab_size=20, d_model=16, ffn_dim=32, heads=2, encoder_layers=1, decoder_layers=1
)


def build(seed: int, config: ModelConfig = CONFIG) -> Transformer:
    torch.manual_seed(seed)
    return Transformer(config).eval()


def saved(path: Path, seed: int, **extra: object) -> Path:
    save_checkpoint(path, model_checkpoint(build(seed), **extra))
    return path


def test_a_loaded_model_computes_the_same_outputs(tmp_path: Path) -> None:
    model = build(0)
    save_checkpoint(tmp_path / "model.pt", model_checkpoint(model, update=7))
    ids = torch.tensor([[5, 6, 3]])

    loaded, payload = load_model(tmp_path / "model.pt")

    assert payload["update"] == 7
    assert loaded.config == CONFIG
    assert not loaded.training
    assert torch.equal(loaded(ids, ids), model(ids, ids))


def test_a_failed_save_keeps_the_previous_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = saved(tmp_path / "model.pt", 0, update=1)
    previous = path.read_bytes()

    def interrupted(payload: object, target: Path) -> None:
        target.write_bytes(b"partial")
        raise KeyboardInterrupt

    monkeypatch.setattr(torch, "save", interrupted)
    with pytest.raises(KeyboardInterrupt):
        saved(path, 1, update=2)

    assert path.read_bytes() == previous
    assert list(tmp_path.iterdir()) == [path]


def test_averaging_takes_the_mean_of_every_weight(tmp_path: Path) -> None:
    paths = [saved(tmp_path / f"{seed}.pt", seed, update=seed) for seed in (1, 2, 3)]

    averaged = average_checkpoints(paths)

    weights = [load_model(path)[0].state_dict() for path in paths]
    for name, value in averaged["model"].items():
        torch.testing.assert_close(value, sum(w[name] for w in weights) / 3)
        assert value.dtype == weights[0][name].dtype
    assert averaged["update"] == 3
    assert averaged["averaged_from"] == ["1.pt", "2.pt", "3.pt"]
    save_checkpoint(tmp_path / "averaged.pt", averaged)
    load_model(tmp_path / "averaged.pt")


@pytest.mark.parametrize(
    "other",
    [
        {"config": ModelConfig(vocab_size=21, d_model=16, heads=2)},
        {"tokenizer_sha256": "different"},
    ],
)
def test_checkpoints_of_different_models_are_not_averaged(tmp_path: Path, other: dict) -> None:
    first = saved(tmp_path / "a.pt", 0, tokenizer_sha256="same", update=1)
    extra = {"tokenizer_sha256": "same", "update": 2} | other
    model = build(0, extra.pop("config", CONFIG))
    save_checkpoint(tmp_path / "b.pt", model_checkpoint(model, **extra))

    with pytest.raises(ValueError, match="differ"):
        average_checkpoints([first, tmp_path / "b.pt"])


def test_averaging_nothing_is_an_error() -> None:
    with pytest.raises(ValueError):
        average_checkpoints([])
