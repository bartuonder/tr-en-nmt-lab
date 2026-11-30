"""One interface to translate a batch of lines with PyTorch or CTranslate2."""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import ctranslate2
import torch
from torch.nn.utils.rnn import pad_sequence

from nmt.decode import DecodeConfig, beam_search
from nmt.model import Transformer
from nmt.runtime import Precision, autocast
from nmt.tokenizer import BOS_ID, EOS_ID, PAD_ID, Tokenizer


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


class CT2Engine:
    def __init__(
        self,
        model_dir: Path,
        tokenizer: Tokenizer,
        decode: DecodeConfig,
        device: str,
        compute_type: str,
        patience: float = 1.0,
    ) -> None:
        self.translator = ctranslate2.Translator(
            str(model_dir), device=device, compute_type=compute_type
        )
        self.tokenizer, self.decode, self.patience = tokenizer, decode, patience
        self.vocabulary = tokenizer.vocabulary()
        self.ids = {piece: index for index, piece in enumerate(self.vocabulary)}

    def translate_batch(self, lines: Sequence[str]) -> Translations:
        results = self.translator.translate_batch(
            self.source_tokens(lines),
            beam_size=self.decode.beam_size,
            length_penalty=self.decode.length_penalty,
            patience=self.patience,
            max_decoding_length=self.decode.max_length,
            min_decoding_length=0,
            max_input_length=0,
            suppress_sequences=[[self.vocabulary[PAD_ID]], [self.vocabulary[BOS_ID]]],
        )
        outputs = [[self.ids[piece] for piece in result.hypotheses[0]] for result in results]
        return Translations(self.tokenizer.decode(outputs), sum(map(len, outputs)))

    def source_tokens(self, lines: Sequence[str]) -> list[list[str]]:
        """The pieces of each line with the end token, as ids map to them."""
        encoded = self.tokenizer.encode(lines)
        return [[self.vocabulary[i] for i in [*ids, EOS_ID]] for ids in encoded]
