"""Draw sentences of one run for a manual error analysis. Run from the repository root."""

import argparse
import json
from pathlib import Path

from nmt.analysis import sample_sentences
from nmt.files import atomic_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True, help="results file of a run")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--split", choices=["valid", "test"], default="valid")
    parser.add_argument("--count", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    run = json.loads(args.results.read_text(encoding="utf-8"))
    lines = [f"# {run['name']}: {args.count} {args.split} sentences (sampling seed {args.seed})"]
    for sample in sample_sentences(run, args.split, args.count, args.seed):
        lines += [
            "",
            f"## Line {sample['line']}",
            "",
            f"- source: {sample['source']}",
            f"- reference: {sample['reference']}",
            f"- output: {sample['hypothesis']}",
        ]
    with atomic_path(args.out) as temporary:
        temporary.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
