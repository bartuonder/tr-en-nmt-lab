"""Device, precision and allocator settings shared by training and inference."""

import os
from typing import Literal

import torch

Device = Literal["auto", "cpu", "cuda"]
Precision = Literal["fp32", "bf16"]


def resolve_device(name: Device, local_rank: int = 0) -> torch.device:
    if name == "cpu" or (name == "auto" and not torch.cuda.is_available()):
        return torch.device("cpu")
    if not torch.cuda.is_available():
        raise ValueError("device 'cuda' was requested but CUDA is not available")
    return torch.device("cuda", local_rank)


def prefer_expandable_segments() -> None:
    """Limit CUDA memory fragmentation from batches of changing shape.

    Takes effect only before the first GPU allocation. A value set by the user is kept.
    """
    os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")


def autocast(device: torch.device, precision: Precision) -> torch.autocast:
    return torch.autocast(device.type, dtype=torch.bfloat16, enabled=precision == "bf16")
