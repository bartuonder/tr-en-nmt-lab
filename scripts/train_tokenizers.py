"""Train every tokenizer of the study and record its statistics. Run from the repository root."""

import argparse
from pathlib import Path
from typing import Any

from nmt.config import add_config_args, load_config
from nmt.files import write_json
from nmt.tokenizer import TokenizerSweepConfig, run_tokenizer_sweep


def print_table(stats: dict[str, Any]) -> None:
    lines = stats["valid_lines"]
    print(f"{'tokenizer':<15}{'fert tr':>9}{'fert en':>9}{'unk tr/en':>11}{'exact tr/en':>16}")
    for row in stats["tokenizers"]:
        unknown = f"{row['unknown_pieces_source']}/{row['unknown_pieces_target']}"
        exact = f"{row['round_trip_exact_lines_source']}/{row['round_trip_exact_lines_target']}"
        print(
            f"{row['name']:<15}{row['fertility_source']:>9.3f}{row['fertility_target']:>9.3f}"
            f"{unknown:>11}{exact:>11} of {lines}"
        )
    print(f"git commit: {stats['git_commit']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_config_args(parser)
    args = parser.parse_args()
    config = load_config(TokenizerSweepConfig, args.config, args.overrides)
    stats = run_tokenizer_sweep(config)
    write_json(Path(config.stats_path), stats)
    print_table(stats)


if __name__ == "__main__":
    main()
