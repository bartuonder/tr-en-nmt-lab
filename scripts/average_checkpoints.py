"""Average the checkpoints of the finished averaging study. Run from the repository root."""

import argparse
from pathlib import Path

from nmt.averaging import average_run
from nmt.config import load_config
from nmt.files import write_json
from nmt.provenance import git_commit
from nmt.runtime import prefer_expandable_segments
from nmt.study import StudyConfig, plan_runs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=Path("configs/studies/averaging.yaml"))
    # Stated in docs/averaging_plan.md before the run.
    parser.add_argument("--candidates", type=int, nargs="+", default=[3, 5, 10])
    parser.add_argument("--work", type=Path, default=Path("runs/averaging/average"))
    parser.add_argument("--out", type=Path, default=Path("results/averaging/summary.json"))
    args = parser.parse_args()
    if args.out.exists():
        # The test set is translated once; a new evaluation needs another output file.
        print(f"{args.out} exists; nothing to do")
        return
    study = load_config(StudyConfig, args.study)
    (run,) = plan_runs(study)
    commit = git_commit()
    prefer_expandable_segments()
    result = average_run(
        Path(study.runs_dir) / run.name, study.evaluation, args.candidates, args.work
    )
    write_json(args.out, {"git_commit": commit, **result})
    for split, found in result["comparisons"].items():
        print(
            f"{split}: average of {result['chosen_count']} minus final: "
            f"chrF++ {found['chrf_delta']:+.2f} (p {found['chrf_p']:.3f}), "
            f"BLEU {found['bleu_delta']:+.2f} (p {found['bleu_p']:.3f})"
        )


if __name__ == "__main__":
    main()
