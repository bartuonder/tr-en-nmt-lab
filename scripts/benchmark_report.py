"""Write the benchmark table, figure and analysis from the results. Run from the repo root."""

import argparse
import json
from pathlib import Path

from nmt.benchmark import variant_path
from nmt.benchmark_config import BenchmarkConfig, benchmark_models
from nmt.benchmark_report import (
    expectations,
    markdown_benchmark,
    pareto_figure,
    table,
    write_csv,
)
from nmt.config import add_config_args, load_config
from nmt.files import atomic_path, write_json
from nmt.provenance import git_commit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_config_args(parser)
    parser.add_argument("--markdown", type=Path, default=Path("docs/benchmark.md"))
    parser.add_argument("--figure", type=Path, default=Path("docs/figures/pareto.png"))
    args = parser.parse_args()
    config = load_config(BenchmarkConfig, args.config, args.overrides)
    commit = git_commit()
    results = Path(config.results_dir)
    models = benchmark_models(config)
    paths = [variant_path(config, m["name"], engine) for m in models for engine in config.engines]
    missing = [str(path) for path in paths if not path.exists()]
    if missing:
        raise SystemExit(f"variants not measured: {', '.join(missing)}")
    variants = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    checkpoints = {m["name"]: m["checkpoint"]["sha256"] for m in models}
    if any(v["checkpoint_sha256"] != checkpoints[v["model"]] for v in variants):
        raise SystemExit("a variant was measured with another checkpoint")
    teacher = models[0]["name"]
    rows = table(variants, teacher)
    read = expectations(rows, teacher)
    equivalence = json.loads((results / "equivalence.json").read_text(encoding="utf-8"))
    write_csv(results / "benchmark.csv", rows)
    write_json(results / "rq4.json", {"git_commit": commit, "rows": rows, "expectations": read})
    pareto_figure(args.figure, rows)
    figure = args.figure.relative_to(args.markdown.parent).as_posix()
    with atomic_path(args.markdown) as temporary:
        text = markdown_benchmark(rows, read, equivalence, variants, figure)
        temporary.write_text(text, encoding="utf-8")
    print(f"{len(rows)} variants -> {args.markdown}, {args.figure}")


if __name__ == "__main__":
    main()
