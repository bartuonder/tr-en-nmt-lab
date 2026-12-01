"""Count the labels of the manual error analysis. Run from the repository root."""

import argparse
import json
from pathlib import Path

from nmt.error_analysis import summarise
from nmt.files import sha256_file, write_json
from nmt.provenance import git_commit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, default=Path("docs/error_annotations.json"))
    parser.add_argument("--runs", type=Path, default=Path("results/runs"))
    parser.add_argument("--out", type=Path, default=Path("results/error_analysis.json"))
    args = parser.parse_args()
    commit = git_commit()
    labels = json.loads(args.labels.read_text(encoding="utf-8"))
    run = json.loads((args.runs / f"{labels['run']}.json").read_text(encoding="utf-8"))
    summary = summarise(labels, run)
    provenance = {"labels": str(args.labels), "labels_sha256": sha256_file(args.labels)}
    write_json(args.out, {"git_commit": commit, **provenance, **summary})
    print(f"{summary['sentences']} sentences: {summary['severity']}")


if __name__ == "__main__":
    main()
