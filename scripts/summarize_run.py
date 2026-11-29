"""Write the results file of a finished training run. Run from the repository root."""

import argparse
from pathlib import Path

from nmt.files import write_json
from nmt.provenance import git_commit
from nmt.report import summarize_run


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--plan", type=int, nargs="+", default=[], help="update counts")
    parser.add_argument("--gpu-log", type=Path, help="sampled nvidia-smi CSV")
    parser.add_argument("--evaluation", nargs="+", default=[], metavar="NAME=JSON")
    args = parser.parse_args()
    commit = git_commit()
    evaluations = {name: Path(path) for name, path in (e.split("=", 1) for e in args.evaluation)}
    result = summarize_run(args.run, args.plan, args.gpu_log, evaluations)
    write_json(args.out, {"git_commit": commit, **result})
    print(
        f"{args.out}: {result['updates']} updates, {result['updates_per_second']:.2f} updates/s, "
        f"{result['target_tokens_per_second']:,.0f} target tokens/s"
    )
    for row in result.get("extrapolation", []):
        print(
            f"  {row['updates']:>7} updates = {row['epochs']:6.1f} epochs: "
            f"{row['total_hours']:.2f} h ({row['validation_hours']:.2f} h validation)"
        )


if __name__ == "__main__":
    main()
