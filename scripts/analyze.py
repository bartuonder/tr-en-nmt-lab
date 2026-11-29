"""Answer the research questions from the results files. Run from the repository root."""

import argparse
import json
from pathlib import Path

from nmt.analysis import analyse, markdown_analysis, top_configurations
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
    parser.add_argument("--out", type=Path, default=Path("results/analysis.json"))
    parser.add_argument("--doc", type=Path, default=Path("docs/analysis.md"))
    parser.add_argument("--top", type=int, help="only print the best configurations on validation")
    args = parser.parse_args()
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
    result = analyse(runs, replicas, references)
    write_json(args.out, {"git_commit": commit, **result})
    with atomic_path(args.doc) as temporary:
        temporary.write_text(markdown_analysis(result), encoding="utf-8")
    teacher = result["teacher"]
    print(f"top two: {', '.join(result['top_two'])}; teacher: {teacher['run']} -> {args.doc}")


if __name__ == "__main__":
    main()
