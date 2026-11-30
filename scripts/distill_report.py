"""Write the distillation tables from the results files. Run from the repository root."""

import argparse
import json
from pathlib import Path

from nmt.config import load_config
from nmt.distill_report import markdown_students, summarize_students, write_student_csv
from nmt.files import atomic_path, write_json
from nmt.provenance import git_commit
from nmt.study import StudyConfig
from nmt.study_report import collect_runs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", type=Path, default=Path("results/teacher.json"))
    parser.add_argument("--teacher-results", type=Path, default=Path("results/runs"))
    parser.add_argument("--students", type=Path, default=Path("configs/studies/students.yaml"))
    parser.add_argument("--out", type=Path, default=Path("results/m6/summary.json"))
    parser.add_argument("--csv", type=Path, default=Path("results/m6/students.csv"))
    parser.add_argument("--markdown", type=Path, default=Path("docs/distillation.md"))
    args = parser.parse_args()
    commit = git_commit()
    name = json.loads(args.teacher.read_text(encoding="utf-8"))["teacher"]
    teacher = json.loads((args.teacher_results / f"{name}.json").read_text(encoding="utf-8"))
    students, missing = collect_runs([load_config(StudyConfig, args.students)])
    if missing:
        raise SystemExit(f"students without results: {', '.join(missing)}")
    # Keep the order of the study: each size distilled and on real data.
    order = [variant.name for variant in load_config(StudyConfig, args.students).variants]
    students.sort(key=lambda run: next(i for i, v in enumerate(order) if run["name"].startswith(v)))
    summary = summarize_students(teacher, students)
    write_json(args.out, {"git_commit": commit, **summary})
    write_student_csv(args.csv, summary)
    with atomic_path(args.markdown) as temporary:
        temporary.write_text(markdown_students(summary), encoding="utf-8")
    print(f"{len(students)} students -> {args.markdown}")


if __name__ == "__main__":
    main()
