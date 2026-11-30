"""Write the tables and figures of a study from its results files. Run from the repository root."""

import argparse
from pathlib import Path

from nmt.config import load_config
from nmt.documents import write_documents
from nmt.files import atomic_path
from nmt.study import StudyConfig
from nmt.study_report import collect_runs, markdown_report, write_csv, write_figures


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--studies",
        type=Path,
        nargs="+",
        default=[Path("configs/studies/ablation.yaml")],
        help="study configs whose runs are reported",
    )
    parser.add_argument("--csv", type=Path, default=Path("results/ablation.csv"))
    parser.add_argument("--markdown", type=Path, default=Path("docs/ablation.md"))
    parser.add_argument("--figures", type=Path, default=Path("docs/figures"))
    parser.add_argument(
        "--docs", action="store_true", help="also write the README, report and model card"
    )
    args = parser.parse_args()
    runs, missing = collect_runs([load_config(StudyConfig, path) for path in args.studies])
    if not runs:
        raise SystemExit("none of these studies has results yet")
    write_csv(args.csv, runs)
    figures = write_figures(args.figures, runs)
    text = markdown_report(runs, missing)
    images = "".join(f"\n![]({path.relative_to(args.markdown.parent)})\n" for path in figures)
    with atomic_path(args.markdown) as temporary:
        temporary.write_text(f"{text}\n## Figures\n{images}", encoding="utf-8")
    print(f"{len(runs)} runs ({len(missing)} without results) -> {args.csv}, {args.markdown}")
    if args.docs:
        print(f"documents -> {', '.join(map(str, write_documents()))}")


if __name__ == "__main__":
    main()
