"""Apply the teacher rule and score the chosen teacher on the test set. Run from the repo root."""

import argparse
import json
from pathlib import Path

from nmt.analysis import teacher_check
from nmt.config import load_config
from nmt.files import write_json
from nmt.provenance import git_commit
from nmt.study import StudyConfig, run_study
from nmt.study_report import collect_runs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--baseline", type=Path, default=Path("results/runs/unigram_8000-d0.1-s1.json")
    )
    parser.add_argument("--study", type=Path, default=Path("configs/studies/teacher.yaml"))
    parser.add_argument("--out", type=Path, default=Path("results/teacher.json"))
    args = parser.parse_args()
    runs, missing = collect_runs([load_config(StudyConfig, args.study)])
    if missing or len(runs) != 1:
        raise SystemExit(f"the study must have one finished run; missing: {missing}")
    commit = git_commit()
    decision = teacher_check(json.loads(args.baseline.read_text(encoding="utf-8")), runs[0])
    write_json(args.out, {"git_commit": commit, **decision})
    print(
        f"{decision['candidate']} {decision['candidate_valid_chrf']:.2f} against "
        f"{decision['baseline']} {decision['baseline_valid_chrf']:.2f} "
        f"({decision['difference']:+.2f}, needed {decision['margin_required']:g}): "
        f"teacher is {decision['teacher']}"
    )
    # The candidate was only scored on validation. Its test set is translated if it was chosen.
    if decision["teacher"] == decision["candidate"] and runs[0]["test"] is None:
        report = run_study(args.study, ["evaluation.test=true"])
        if report["runs"][0]["status"] != "finished":
            raise SystemExit("the test set evaluation of the new teacher failed")


if __name__ == "__main__":
    main()
