"""Answer the research questions from the results files. Run from the repository root."""

import argparse
import json
from pathlib import Path

from nmt.analysis import analyse, markdown_analysis, select_dropout, top_configurations
from nmt.config import load_config
from nmt.files import atomic_path, write_json
from nmt.provenance import git_commit
from nmt.study import StudyConfig
from nmt.study_report import collect_runs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=Path("configs/studies/ablation.yaml"))
    parser.add_argument("--seeds", type=Path, default=Path("configs/studies/seeds.yaml"))
    parser.add_argument("--references", type=Path, default=Path("results/references"))
    parser.add_argument(
        "--teacher", type=Path, default=Path("results/teacher.json"), help="used if present"
    )
    parser.add_argument("--teacher-study", type=Path, default=Path("configs/studies/teacher.yaml"))
    parser.add_argument("--out", type=Path, default=Path("results/analysis.json"))
    parser.add_argument("--doc", type=Path, default=Path("docs/analysis.md"))
    parser.add_argument("--top", type=int, help="only print the best configurations on validation")
    parser.add_argument("--dropout", type=Path, help="only apply the dropout rules to this study")
    parser.add_argument("--dropout-out", type=Path, default=Path("results/dropout_selection.json"))
    args = parser.parse_args()
    if args.dropout:
        runs, missing = collect_runs([load_config(StudyConfig, args.dropout)])
        if missing:
            raise SystemExit(f"runs without results: {', '.join(missing)}")
        commit = git_commit()
        # Window and threshold as fixed in the analysis plan.
        choice = select_dropout(runs, window=5000, min_improvement=0.01)
        write_json(args.dropout_out, {"git_commit": commit, **choice})
        for candidate in choice["candidates"]:
            print(
                f"dropout {candidate['dropout']:g}: validation chrF++ "
                f"{candidate['valid_chrf']:.2f}, loss improvement in the last window "
                f"{candidate['relative_improvement']:+.2%}"
            )
        print(
            f"chosen dropout {choice['chosen_dropout']:g}; "
            f"extend the update budget: {choice['extend_budget']}"
        )
        return
    runs, missing = collect_runs([load_config(StudyConfig, args.study)])
    if missing:
        raise SystemExit(f"runs without results: {', '.join(missing)}")
    if args.top:
        for name in top_configurations(runs, args.top):
            print(name)
        return
    commit = git_commit()
    replicas, missing = collect_runs([load_config(StudyConfig, args.seeds)])
    if missing:
        raise SystemExit(f"runs without results: {', '.join(missing)}")
    references = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted(args.references.glob("*.json"))
    ]
    check, candidates = None, []
    if args.teacher.exists():
        check = json.loads(args.teacher.read_text(encoding="utf-8"))
        candidates, _ = collect_runs([load_config(StudyConfig, args.teacher_study)])
    result = analyse(runs, replicas, references, check, candidates)
    write_json(args.out, {"git_commit": commit, **result})
    with atomic_path(args.doc) as temporary:
        temporary.write_text(markdown_analysis(result), encoding="utf-8")
    print(
        f"top two: {', '.join(result['top_two'])}; teacher: {result['final_teacher']} -> {args.doc}"
    )


if __name__ == "__main__":
    main()
