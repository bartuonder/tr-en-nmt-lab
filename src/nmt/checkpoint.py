"""Saving, loading and averaging checkpoints."""

from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch

from nmt.files import atomic_path
from nmt.model import ModelConfig, Transformer


def save_checkpoint(path: Path, payload: dict[str, Any]) -> None:
    # Atomic, so an interruption during the write cannot destroy the previous checkpoint.
    with atomic_path(path) as temporary:
        torch.save(payload, temporary)


def load_checkpoint(path: Path, device: str | torch.device = "cpu") -> dict[str, Any]:
    return torch.load(path, map_location=device, weights_only=True)


def model_checkpoint(model: Transformer, **extra: Any) -> dict[str, Any]:
    return {"model_config": asdict(model.config), "model": model.state_dict(), **extra}


def load_model(
    path: Path, device: str | torch.device = "cpu"
) -> tuple[Transformer, dict[str, Any]]:
    """Return the model in evaluation mode together with the checkpoint contents."""
    payload = load_checkpoint(path, device)
    model = Transformer(ModelConfig(**payload["model_config"]))
    model.load_state_dict(payload["model"])
    return model.to(device).eval(), payload


def average_checkpoints(paths: Sequence[Path]) -> dict[str, Any]:
    """Average the weights of checkpoints of one model; other entries come from the last."""
    if not paths:
        raise ValueError("no checkpoints to average")
    payloads = [load_checkpoint(path) for path in paths]
    for key in ("model_config", "tokenizer_sha256"):
        if any(payload.get(key) != payloads[0].get(key) for payload in payloads):
            raise ValueError(f"cannot average: checkpoints differ in {key}")
    averaged = {
        name: torch.stack([p["model"][name].double() for p in payloads]).mean(dim=0).to(value.dtype)
        for name, value in payloads[0]["model"].items()
    }
    return payloads[-1] | {"model": averaged, "averaged_from": [path.name for path in paths]}
