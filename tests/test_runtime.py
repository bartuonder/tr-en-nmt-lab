import os

import pytest
import torch

from nmt.runtime import autocast, prefer_expandable_segments, resolve_device


def test_cpu_can_always_be_chosen() -> None:
    assert resolve_device("cpu") == torch.device("cpu")


@pytest.mark.parametrize(("available", "expected"), [(True, "cuda:1"), (False, "cpu")])
def test_auto_uses_a_gpu_when_there_is_one(
    monkeypatch: pytest.MonkeyPatch, available: bool, expected: str
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: available)

    assert resolve_device("auto", local_rank=1) == torch.device(expected)


def test_asking_for_a_missing_gpu_is_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    with pytest.raises(ValueError, match="CUDA"):
        resolve_device("cuda")


@pytest.mark.parametrize(
    ("precision", "dtype"), [("bf16", torch.bfloat16), ("fp32", torch.float32)]
)
def test_autocast_follows_the_precision(precision: str, dtype: torch.dtype) -> None:
    a = torch.ones(2, 2)

    with autocast(torch.device("cpu"), precision):
        assert (a @ a).dtype == dtype


@pytest.mark.parametrize(
    ("preset", "expected"),
    [(None, "expandable_segments:True"), ("max_split_size_mb:64", "max_split_size_mb:64")],
)
def test_the_allocator_setting_respects_the_user(
    monkeypatch: pytest.MonkeyPatch, preset: str | None, expected: str
) -> None:
    monkeypatch.setenv("PYTORCH_ALLOC_CONF", preset or "")
    if preset is None:
        monkeypatch.delenv("PYTORCH_ALLOC_CONF")

    prefer_expandable_segments()

    assert os.environ["PYTORCH_ALLOC_CONF"] == expected
