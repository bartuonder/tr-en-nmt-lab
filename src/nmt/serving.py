"""Load a serving bundle and translate with it. Needs CTranslate2 and SentencePiece only."""

import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import ctranslate2

from nmt.ct2_runtime import CT2Translator
from nmt.files import sha256_file
from nmt.tokenizer import Tokenizer

INFO_FILE = "bundle.json"
TOKENIZER_FILE = "tokenizer.model"
# Types a CPU cannot compute in, and what is used there instead.
CPU_COMPUTE_TYPES = {"float16": "float32", "int8_float16": "int8_float32"}


@dataclass(frozen=True)
class BundleInfo:
    """What a bundle directory holds and how its model decodes."""

    model: str
    checkpoint_sha256: str
    compute_type: str
    beam_size: int
    length_penalty: float
    max_length: int
    patience: float
    # Pieces per input sentence, counting the end token.
    max_input_tokens: int
    # SHA-256 of every other file in the bundle.
    files: dict[str, str]


def write_info(directory: Path, info: BundleInfo) -> None:
    text = json.dumps(asdict(info), indent=2)
    (directory / INFO_FILE).write_text(f"{text}\n", encoding="utf-8")


def read_info(directory: Path) -> BundleInfo:
    """Read the description of a bundle after verifying its files."""
    path = directory / INFO_FILE
    if not path.is_file():
        raise ValueError(f"{directory} is not a serving bundle: {INFO_FILE} is missing")
    info = BundleInfo(**json.loads(path.read_text(encoding="utf-8")))
    for name, checksum in info.files.items():
        file = directory / name
        if not file.is_file() or sha256_file(file) != checksum:
            raise ValueError(f"{file} is missing or differs from the bundle description")
    return info


class Translator:
    def __init__(self, directory: Path, device: str = "auto") -> None:
        self.info = read_info(directory)
        if device == "auto":
            device = "cuda" if ctranslate2.get_cuda_device_count() else "cpu"
        requested = self.info.compute_type
        if device == "cpu":
            requested = CPU_COMPUTE_TYPES.get(requested, requested)
        self._engine = CT2Translator(
            directory,
            Tokenizer(directory / TOKENIZER_FILE),
            device,
            requested,
            beam_size=self.info.beam_size,
            length_penalty=self.info.length_penalty,
            max_length=self.info.max_length,
            patience=self.info.patience,
        )
        self.device = device
        # What the library computes in, which can differ from the request.
        self.compute_type: str = self._engine.translator.compute_type

    def problem(self, sentence: str) -> str | None:
        """Why a sentence cannot be translated, or None if it can."""
        if not sentence.strip():
            return "empty sentence"
        pieces = len(self._engine.source_tokens([sentence])[0])
        if pieces > self.info.max_input_tokens:
            return f"sentence has {pieces} pieces, more than {self.info.max_input_tokens}"
        return None

    def translate(self, sentences: Sequence[str]) -> list[str]:
        """Translate the sentences as one batch."""
        return self._engine.generate(sentences)[0]
