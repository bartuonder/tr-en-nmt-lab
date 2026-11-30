import types
from importlib import metadata
from pathlib import Path

import pytest

from nmt import ct2_runtime


def package(monkeypatch: pytest.MonkeyPatch, files: list | None) -> None:
    def listed(name: str) -> list | None:
        assert name == "nvidia-cublas-cu12"
        if files is None:
            raise metadata.PackageNotFoundError(name)
        return files

    monkeypatch.setattr(ct2_runtime.metadata, "files", listed)


def test_cuda_libraries_are_found_through_their_package(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    names = ["libcublas.so.12", "libnvblas.so.12", "libcublasLt.so.12"]
    files = [
        types.SimpleNamespace(name=name, locate=lambda name=name: tmp_path / name) for name in names
    ]
    package(monkeypatch, files)

    # The library that the other one needs comes first.
    assert ct2_runtime.cuda_libraries() == [
        tmp_path / "libcublasLt.so.12",
        tmp_path / "libcublas.so.12",
    ]


def test_without_the_package_nothing_is_loaded(monkeypatch: pytest.MonkeyPatch) -> None:
    package(monkeypatch, None)

    assert ct2_runtime.cuda_libraries() == []
    ct2_runtime.load_cuda_libraries()
