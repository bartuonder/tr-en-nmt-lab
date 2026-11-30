"""Collect an exported model and its tokenizer into a directory that the servers load."""

import json
import shutil
from dataclasses import dataclass
from pathlib import Path

from nmt.benchmark_config import BenchmarkConfig, checked_checkpoint, export_path
from nmt.checkpoint import load_model
from nmt.config import load_config
from nmt.decode import DecodeConfig
from nmt.export import export_model
from nmt.files import atomic_path, sha256_file
from nmt.serving import TOKENIZER_FILE, BundleInfo, read_info, write_info
from nmt.tokenizer import Tokenizer


@dataclass
class ServingConfig:
    bundles_dir: str = "runs/serving"
    compute_type: str = "int8_float16"
    # Results file of each model that can be served, by the name the servers use.
    student: str = "results/students/kd-6x2-d512-unigram_8000-d0.1-s1.json"
    teacher: str = "results/runs/unigram_8000-d0.3-s1.json"
    # Says where the exports are and which search setting they were checked with.
    benchmark: str = "configs/benchmark.yaml"


def build_bundle(config: ServingConfig, name: str) -> Path:
    """Create ``bundles_dir/name`` and return it; an identical bundle is left as it is."""
    benchmark = load_config(BenchmarkConfig, Path(config.benchmark))
    result = json.loads(Path(getattr(config, name)).read_text(encoding="utf-8"))
    checked_checkpoint(result)
    export = export_path(benchmark, result, config.compute_type)
    if not export.is_dir():
        raise ValueError(f"{export} does not exist; run scripts/export_models.py first")
    tokenizer = Path(result["tokenizer"])
    sources = {path.name: path for path in sorted(export.iterdir())}
    sources[TOKENIZER_FILE] = tokenizer
    info = BundleInfo(
        model=result["name"],
        checkpoint_sha256=result["checkpoint"]["sha256"],
        compute_type=config.compute_type,
        beam_size=result["decode"]["beam_size"],
        length_penalty=result["selection"]["length_penalty"],
        max_length=result["decode"]["max_length"],
        patience=benchmark.patience,
        max_input_tokens=result["training"]["config"]["model"]["max_positions"],
        files={file: sha256_file(path) for file, path in sources.items()},
    )
    target = Path(config.bundles_dir) / name
    if target.exists():
        if read_info(target) != info:
            raise ValueError(f"{target} holds another bundle; move it away to build this one")
        return target
    with atomic_path(target) as directory:
        directory.mkdir()
        for file, path in sources.items():
            shutil.copyfile(path, directory / file)
        write_info(directory, info)
        # A container user other than the owner has to read the files.
        directory.chmod(0o755)
    return target


def bundle_from_checkpoint(
    checkpoint: Path,
    tokenizer_path: Path,
    target: Path,
    *,
    compute_type: str,
    decode: DecodeConfig,
    patience: float,
) -> Path:
    """Export a checkpoint straight into a new bundle, for models without evaluation results."""
    if target.exists():
        raise ValueError(f"{target} exists; move it away to build another bundle")
    model, payload = load_model(checkpoint)
    if payload["tokenizer_sha256"] != sha256_file(tokenizer_path):
        raise ValueError(f"{checkpoint} was trained with a different tokenizer")
    with atomic_path(target) as directory:
        export_model(model, Tokenizer(tokenizer_path), directory, compute_type)
        shutil.copyfile(tokenizer_path, directory / TOKENIZER_FILE)
        files = {path.name: sha256_file(path) for path in sorted(directory.iterdir())}
        info = BundleInfo(
            model=checkpoint.parent.parent.name,
            checkpoint_sha256=sha256_file(checkpoint),
            compute_type=compute_type,
            beam_size=decode.beam_size,
            length_penalty=decode.length_penalty,
            max_length=decode.max_length,
            patience=patience,
            max_input_tokens=model.config.max_positions,
            files=files,
        )
        write_info(directory, info)
        directory.chmod(0o755)
    return target
