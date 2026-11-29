"""Report the parameter count of a model config for several vocabulary sizes."""

import argparse
from dataclasses import asdict, replace
from pathlib import Path

from nmt.config import add_config_args, load_config
from nmt.files import write_json
from nmt.model import ModelConfig, Transformer, parameter_report
from nmt.provenance import git_commit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_config_args(parser)
    parser.add_argument("--vocab-sizes", type=int, nargs="+", default=[8000, 16000, 32000])
    parser.add_argument("--out", type=Path, default=Path("results/parameter_counts.json"))
    args = parser.parse_args()
    config = load_config(ModelConfig, args.config, args.overrides)
    commit = git_commit()
    rows = []
    print(f"{'vocab':>7}{'embedding':>14}{'encoder':>14}{'decoder':>14}{'total':>14}")
    for size in args.vocab_sizes:
        report = parameter_report(Transformer(replace(config, vocab_size=size)))
        rows.append({"vocab_size": size, **report})
        print(f"{size:>7}" + "".join(f"{value:>14,}" for value in report.values()))
    write_json(args.out, {"git_commit": commit, "model": asdict(config), "parameters": rows})


if __name__ == "__main__":
    main()
