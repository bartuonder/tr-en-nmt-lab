"""Download, verify and prepare WMT16 Turkish-English. Run from the repository root."""

import argparse
from pathlib import Path
from typing import Any

from nmt.config import add_config_args, load_config
from nmt.files import write_json
from nmt.wmt16 import DataConfig, prepare_wmt16, update_readme


def print_summary(stats: dict[str, Any]) -> None:
    train = stats["splits"]["train"]
    rows = [
        ("train", "before", train["before"]),
        ("train", "after", train["after"]),
        ("valid", "unfiltered", stats["splits"]["valid"]["counts"]),
        ("test", "unfiltered", stats["splits"]["test"]["counts"]),
    ]
    print(f"{'split':<7}{'state':<12}{'pairs':>10}{'tr words':>12}{'en words':>12}")
    for split, state, counts in rows:
        print(
            f"{split:<7}{state:<12}{counts['pairs']:>10,}"
            f"{counts['source_words']:>12,}{counts['target_words']:>12,}"
        )
    print(f"removed from train: {train['removed']}")
    print(f"train overlap with held-out splits: {stats['train_overlap']}")
    print(f"verification: {stats['verification']}")
    print(f"git commit: {stats['git_commit']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_config_args(parser)
    args = parser.parse_args()
    config = load_config(DataConfig, args.config, args.overrides)
    stats = prepare_wmt16(config)
    write_json(Path(config.stats_path), stats)
    update_readme(Path(config.readme_path), stats)
    print_summary(stats)


if __name__ == "__main__":
    main()
