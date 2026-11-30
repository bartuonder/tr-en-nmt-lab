"""Record the environment and the Weights & Biases run ids. Run from the repository root.

Runs also record their own commit, versions and ids in their results files.
"""

import argparse
import json
from pathlib import Path

from nmt.environment import describe_environment, wandb_runs
from nmt.files import write_json
from nmt.provenance import git_commit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--out", type=Path, default=Path("results/environment.json"))
    args = parser.parse_args()
    commit = git_commit()
    contents = [json.loads(p.read_text("utf-8")) for p in sorted(args.results.rglob("*.json"))]
    runs = wandb_runs([c for c in contents if isinstance(c, dict) and "name" in c])
    write_json(
        args.out,
        {
            "git_commit": commit,
            **describe_environment(),
            # Offline runs have no web links; their ids name the local run directories.
            "wandb": {"mode": "offline", "run_ids": runs},
        },
    )
    print(f"{args.out}: {len(runs)} runs with W&B ids")


if __name__ == "__main__":
    main()
