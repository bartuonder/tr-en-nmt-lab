"""Compare every converted model with PyTorch on validation sentences. Run from the repo root."""

import argparse
from pathlib import Path

from nmt.benchmark_config import (
    BenchmarkConfig,
    benchmark_models,
    checked_checkpoint,
    export_path,
)
from nmt.checkpoint import load_model
from nmt.config import add_config_args, load_config
from nmt.decode import DecodeConfig
from nmt.equivalence import check_model, sample_lines
from nmt.export import QUANTIZATIONS
from nmt.files import read_lines, sha256_file, write_json
from nmt.provenance import git_commit
from nmt.runtime import prefer_expandable_segments, resolve_device
from nmt.tokenizer import Tokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_config_args(parser)
    args = parser.parse_args()
    config = load_config(BenchmarkConfig, args.config, args.overrides)
    commit = git_commit()
    prefer_expandable_segments()
    source = Path(config.valid_source)
    lines = sample_lines(read_lines(source), config.sample_sentences, config.sample_seed)
    models = []
    for result in benchmark_models(config):
        model, _ = load_model(checked_checkpoint(result), resolve_device(config.device))
        exports = {q: export_path(config, result, q) for q in QUANTIZATIONS}
        decode = DecodeConfig(
            result["decode"]["beam_size"],
            result["selection"]["length_penalty"],
            result["decode"]["max_length"],
        )
        tokenizer = Tokenizer(Path(result["tokenizer"]))
        checked = check_model(model, tokenizer, exports, decode, lines, config.patience)
        models.append({"model": result["name"], **checked})
        for row in checked["comparisons"]:
            print(
                f"{result['name']}  {row['setting']} {row['quantization']}  "
                f"lp {row['length_penalty']:g} patience {row['patience']:g}: "
                f"{row['identical']}/{checked['sentences']} identical",
                flush=True,
            )
        print(
            f"  log-probability difference {checked['max_log_probability_difference']:.2e}, "
            f"blocked tokens at most {checked['max_blocked_probability']:.2e}",
            flush=True,
        )
    write_json(
        Path(config.results_dir) / "equivalence.json",
        {
            "git_commit": commit,
            "source": str(source),
            "source_sha256": sha256_file(source),
            "sample_seed": config.sample_seed,
            "models": models,
        },
    )


if __name__ == "__main__":
    main()
