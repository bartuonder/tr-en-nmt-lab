"""Small results files shaped like those of a study, for the report and analysis tests."""

import json
from pathlib import Path

from nmt.files import sha256_file, write_lines

SIZES = (8000, 16000, 32000)


def scored(directory: Path, name: str, split: str, bleu: float, chrf: float) -> dict:
    output = directory / "hyp" / f"{name}.{split}.hyp"
    write_lines(output, [f"{name} {split} line {i}" for i in range(4)])
    return {
        "metrics": {
            "bleu": {"name": "BLEU", "score": bleu, "signature": "tok:13a"},
            "chrf": {"name": "chrF2++", "score": chrf, "signature": "nw:2"},
        },
        "hypotheses": str(output),
        "hypotheses_sha256": sha256_file(output),
    }


def result(
    directory: Path,
    model_type: str,
    size: int,
    chrf: float,
    seed: int = 1,
    dropout: float = 0.3,
    test: bool = True,
) -> dict:
    name = f"{model_type}_{size}-d{dropout}-s{seed}"
    fertility = {8000: 2.2, 16000: 1.9, 32000: 1.7}[size] - 0.01 * (model_type == "unigram")
    content = {
        "name": name,
        "tokenizer_name": f"{model_type}_{size}",
        "model_type": model_type,
        "vocab_size": size,
        "dropout": dropout,
        "seed": seed,
        "updates": 100,
        "epochs": 2.5,
        "parameters": 35_000_000 + size,
        "fertility_source": fertility,
        "fertility_target": fertility - 0.4,
        "training": {
            "train_seconds": 5400.0,
            "peak_vram_reserved_gib": 4.5,
            "restarts": [{"action": "restart"}] if seed == 2 else [],
        },
        "curve": {
            "valid": [
                {"update": u, "nll": 5 - u / 50, "chrf": chrf * u / 100, "bleu": chrf / 2}
                for u in (50, 100)
            ]
        },
        "selection": {"length_penalty": 1.2, "metric": "chrf", "at_grid_edge": False},
        "valid": scored(directory, name, "valid", chrf - 25, chrf),
        "test": scored(directory, name, "test", chrf - 26, chrf - 1) if test else None,
    }
    (directory / f"{name}.json").write_text(json.dumps(content))
    return content
