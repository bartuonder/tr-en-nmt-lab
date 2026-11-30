"""One interface to translate a batch of lines with PyTorch or CTranslate2."""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import torch
from torch.nn.utils.rnn import pad_sequence

from nmt.ct2_runtime import CT2Translator
from nmt.decode import DecodeConfig, beam_search
from nmt.model import Transformer
from nmt.runtime import Precision, autocast
from nmt.tokenizer import EOS_ID, PAD_ID, Tokenizer


@dataclass
class Translations:
    texts: list[str]
    # Pieces generated for all lines together, without end tokens.
    output_tokens: int


class Engine(Protocol):
    def translate_batch(self, lines: Sequence[str]) -> Translations:
        """Translate the lines as one batch, from raw text to raw text."""
        ...


class TorchEngine:
    def __init__(
        self,
        model: Transformer,
        tokenizer: Tokenizer,
        decode: DecodeConfig,
        precision: Precision = "fp32",
    ) -> None:
        self.model, self.tokenizer, self.decode = model.eval(), tokenizer, decode
        self.precision = precision
        self.device = model.embedding.weight.device

    def translate_batch(self, lines: Sequence[str]) -> Translations:
        sources = [torch.tensor([*ids, EOS_ID]) for ids in self.tokenizer.encode(lines)]
        padded = pad_sequence(sources, batch_first=True, padding_value=PAD_ID)
        with autocast(self.device, self.precision):
            hypotheses = beam_search(self.model, padded.to(self.device), self.decode)
        outputs = [hypothesis.tokens for hypothesis in hypotheses]
        return Translations(self.tokenizer.decode(outputs), sum(map(len, outputs)))


class CT2Engine(CT2Translator):
    def __init__(
        self,
        model_dir: Path,
        tokenizer: Tokenizer,
        decode: DecodeConfig,
        device: str,
        compute_type: str,
        patience: float = 1.0,
    ) -> None:
        super().__init__(
            model_dir,
            tokenizer,
            device,
            compute_type,
            beam_size=decode.beam_size,
            length_penalty=decode.length_penalty,
            max_length=decode.max_length,
            patience=patience,
        )

    def translate_batch(self, lines: Sequence[str]) -> Translations:
        return Translations(*self.generate(lines))
