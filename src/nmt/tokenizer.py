"""Joint SentencePiece tokenizer shared by the source and target language."""

from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import sentencepiece as spm

from nmt.files import read_lines, sha256_file
from nmt.provenance import git_commit

PAD_ID, UNK_ID, BOS_ID, EOS_ID = 0, 1, 2, 3

ModelType = Literal["bpe", "unigram"]


@dataclass
class TokenizerConfig:
    model_type: ModelType = "bpe"
    vocab_size: int = 8000
    character_coverage: float = 1.0
    seed: int = 1
    # Part of the recipe: unigram training gives different pieces with another thread count.
    num_threads: int = 8

    @property
    def name(self) -> str:
        return f"{self.model_type}_{self.vocab_size}"


@dataclass
class TokenizerSweepConfig:
    data_dir: str = "data/wmt16_tr_en"
    out_dir: str = "data/tokenizers"
    stats_path: str = "results/tokenizer_stats.json"
    model_types: list[ModelType] = field(default_factory=lambda: ["bpe", "unigram"])
    vocab_sizes: list[int] = field(default_factory=lambda: [8000, 16000, 32000])
    character_coverage: float = 1.0
    seed: int = 1
    num_threads: int = 8


class Tokenizer:
    def __init__(self, model_path: Path) -> None:
        self.model_path = model_path
        self._processor = spm.SentencePieceProcessor(model_file=str(model_path))
        processor = self._processor
        special = (processor.pad_id(), processor.unk_id(), processor.bos_id(), processor.eos_id())
        if special != (PAD_ID, UNK_ID, BOS_ID, EOS_ID):
            raise ValueError(f"{model_path}: special ids (pad, unk, bos, eos) are {special}")

    @property
    def vocab_size(self) -> int:
        return self._processor.get_piece_size()

    def vocabulary(self) -> list[str]:
        """Return the pieces in id order."""
        return [self._processor.id_to_piece(i) for i in range(self.vocab_size)]

    def encode(self, lines: Sequence[str]) -> list[list[int]]:
        """Return the piece ids of each line, without BOS or EOS."""
        return self._processor.encode(list(lines), out_type=int)

    def decode(self, sequences: Sequence[Sequence[int]]) -> list[str]:
        if not sequences:
            return []
        return self._processor.decode([[int(i) for i in sequence] for sequence in sequences])


def train_tokenizer(config: TokenizerConfig, inputs: Sequence[Path], out_dir: Path) -> Path:
    """Train on the lines of all ``inputs`` together and return the model path."""
    out_dir.mkdir(parents=True, exist_ok=True)
    spm.set_random_generator_seed(config.seed)
    spm.SentencePieceTrainer.train(
        input=[str(path) for path in inputs],
        model_prefix=str(out_dir / config.name),
        model_type=config.model_type,
        vocab_size=config.vocab_size,
        character_coverage=config.character_coverage,
        num_threads=config.num_threads,
        pad_id=PAD_ID,
        unk_id=UNK_ID,
        bos_id=BOS_ID,
        eos_id=EOS_ID,
        minloglevel=2,
    )
    return out_dir / f"{config.name}.model"


def tokenization_stats(tokenizer: Tokenizer, lines: Sequence[str]) -> dict[str, Any]:
    """Measure fertility (pieces per whitespace word), unknown pieces and exact round trips."""
    encoded = tokenizer.encode(lines)
    words = sum(len(line.split()) for line in lines)
    pieces = sum(len(ids) for ids in encoded)
    decoded = tokenizer.decode(encoded)
    return {
        "words": words,
        "pieces": pieces,
        "fertility": pieces / words,
        "unknown_pieces": sum(ids.count(UNK_ID) for ids in encoded),
        "round_trip_exact_lines": sum(a == b for a, b in zip(decoded, lines, strict=True)),
    }


def run_tokenizer_sweep(config: TokenizerSweepConfig) -> dict[str, Any]:
    """Train every model type and vocabulary size, and measure each on the validation split."""
    commit = git_commit()
    data_dir, out_dir = Path(config.data_dir), Path(config.out_dir)
    inputs = [data_dir / "train.tr", data_dir / "train.en"]
    valid_files = {"source": data_dir / "valid.tr", "target": data_dir / "valid.en"}
    valid = {side: read_lines(path) for side, path in valid_files.items()}
    rows = []
    for model_type in config.model_types:
        for vocab_size in config.vocab_sizes:
            one = TokenizerConfig(
                model_type=model_type,
                vocab_size=vocab_size,
                character_coverage=config.character_coverage,
                seed=config.seed,
                num_threads=config.num_threads,
            )
            model = train_tokenizer(one, inputs, out_dir)
            tokenizer = Tokenizer(model)
            row: dict[str, Any] = {
                "name": one.name,
                "model_type": model_type,
                "vocab_size": tokenizer.vocab_size,
            }
            for side, lines in valid.items():
                for key, value in tokenization_stats(tokenizer, lines).items():
                    row[f"{key}_{side}"] = value
            row["model_sha256"] = sha256_file(model)
            # The model file also embeds input paths; the vocabulary file does not.
            row["vocab_sha256"] = sha256_file(model.with_suffix(".vocab"))
            rows.append(row)
    return {
        "git_commit": commit,
        "sentencepiece_version": spm.__version__,
        "config": asdict(config),
        "inputs": {path.name: sha256_file(path) for path in inputs},
        "valid_files": {path.name: sha256_file(path) for path in valid_files.values()},
        "valid_lines": len(valid["source"]),
        "tokenizers": rows,
    }
