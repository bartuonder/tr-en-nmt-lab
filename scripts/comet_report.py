"""Compare the COMET scores with chrF++ and BLEU. Run from the repository root."""

import argparse
from pathlib import Path

from nmt.comet_analysis import analyse
from nmt.files import write_json
from nmt.provenance import git_commit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    commit = git_commit()
    analysis = analyse(args.results)
    out = args.results / "comet" / "analysis.json"
    write_json(out, {"git_commit": commit, **analysis})
    for entry in analysis["agreement"]:
        print(
            f"{entry['first']} vs {entry['second']}: Spearman {entry['spearman']:.3f}, "
            f"{len(entry['ordered_differently'])} of {entry['pairs']} pairs ordered differently"
        )
    print(f"-> {out}")


if __name__ == "__main__":
    main()
