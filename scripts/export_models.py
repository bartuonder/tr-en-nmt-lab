"""Convert the teacher and the students to every CTranslate2 type. Run from the repository root."""

import argparse
from pathlib import Path

import ctranslate2

from nmt.benchmark_config import (
    BenchmarkConfig,
    benchmark_models,
    checked_checkpoint,
    export_path,
)
from nmt.checkpoint import load_model
from nmt.config import add_config_args, load_config
from nmt.export import QUANTIZATIONS, export_model
from nmt.files import atomic_path, sha256_file, write_json
from nmt.provenance import git_commit
from nmt.tokenizer import Tokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_config_args(parser)
    args = parser.parse_args()
    config = load_config(BenchmarkConfig, args.config, args.overrides)
    commit = git_commit()
    exports = []
    for model_result in benchmark_models(config):
        checkpoint = checked_checkpoint(model_result)
        tokenizer = Tokenizer(Path(model_result["tokenizer"]))
        model, _ = load_model(checkpoint)
        for quantization in QUANTIZATIONS:
            target = export_path(config, model_result, quantization)
            if not target.exists():
                # An interrupted conversion leaves no directory behind under the final name.
                with atomic_path(target) as temporary:
                    export_model(model, tokenizer, temporary, quantization)
            files = {path.name: path for path in sorted(target.iterdir())}
            exports.append(
                {
                    "model": model_result["name"],
                    "checkpoint_sha256": model_result["checkpoint"]["sha256"],
                    "quantization": quantization,
                    "directory": str(target),
                    "size_bytes": sum(path.stat().st_size for path in files.values()),
                    "files": {name: sha256_file(path) for name, path in files.items()},
                }
            )
            print(f"{target}: {exports[-1]['size_bytes'] / 1e6:.1f} MB", flush=True)
    write_json(
        Path(config.results_dir) / "export.json",
        {"git_commit": commit, "ctranslate2_version": ctranslate2.__version__, "exports": exports},
    )


if __name__ == "__main__":
    main()
