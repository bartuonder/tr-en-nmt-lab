"""Translate with a CTranslate2 export. Importing this module does not need PyTorch."""

import ctypes
from collections.abc import Sequence
from importlib import metadata
from pathlib import Path

import ctranslate2

from nmt.tokenizer import BOS_ID, EOS_ID, PAD_ID, Tokenizer

CUBLAS_PACKAGE = "nvidia-cublas-cu12"


def cuda_libraries() -> list[Path]:
    """The cuBLAS files of its Python package in loading order, or none if it is not installed."""
    # Asked of the package: another package named nvidia can hide its directory from imports.
    try:
        files = metadata.files(CUBLAS_PACKAGE) or []
    except metadata.PackageNotFoundError:
        return []
    found = {file.name: Path(file.locate()) for file in files}
    # The second library depends on the first.
    return [found[name] for name in ("libcublasLt.so.12", "libcublas.so.12") if name in found]


def load_cuda_libraries() -> None:
    """Load cuBLAS where its package is installed; CTranslate2 then finds it by name."""
    for library in cuda_libraries():
        ctypes.CDLL(str(library), mode=ctypes.RTLD_GLOBAL)


class CT2Translator:
    def __init__(
        self,
        model_dir: Path,
        tokenizer: Tokenizer,
        device: str,
        compute_type: str,
        *,
        beam_size: int,
        length_penalty: float,
        max_length: int,
        patience: float,
    ) -> None:
        if device == "cuda":
            load_cuda_libraries()
        self.translator = ctranslate2.Translator(
            str(model_dir), device=device, compute_type=compute_type
        )
        self.tokenizer = tokenizer
        self.vocabulary = tokenizer.vocabulary()
        self.ids = {piece: index for index, piece in enumerate(self.vocabulary)}
        self.options = {
            "beam_size": beam_size,
            "length_penalty": length_penalty,
            "patience": patience,
            "max_decoding_length": max_length,
            "min_decoding_length": 0,
            "max_input_length": 0,
            "suppress_sequences": [[self.vocabulary[PAD_ID]], [self.vocabulary[BOS_ID]]],
        }

    def generate(self, lines: Sequence[str]) -> tuple[list[str], int]:
        """Translate the lines as one batch; also return the number of generated pieces."""
        results = self.translator.translate_batch(self.source_tokens(lines), **self.options)
        outputs = [[self.ids[piece] for piece in result.hypotheses[0]] for result in results]
        return self.tokenizer.decode(outputs), sum(map(len, outputs))

    def source_tokens(self, lines: Sequence[str]) -> list[list[str]]:
        """The pieces of each line with the end token, as ids map to them."""
        encoded = self.tokenizer.encode(lines)
        return [[self.vocabulary[i] for i in [*ids, EOS_ID]] for ids in encoded]
