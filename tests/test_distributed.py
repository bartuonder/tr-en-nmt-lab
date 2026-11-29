import pytest
import torch

from nmt.distributed import process_group


def test_without_torchrun_there_is_one_process(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("WORLD_SIZE", raising=False)

    with process_group("cpu") as process:
        assert (process.rank, process.world_size, process.is_main) == (0, 1, True)
        assert process.device == torch.device("cpu")
        assert process.sum([1, 2.5]) == [1.0, 2.5]
        process.barrier()
    assert not torch.distributed.is_initialized()
