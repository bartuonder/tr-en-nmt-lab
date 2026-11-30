"""Tables and figures of a study, built only from its results files."""

import csv
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from matplotlib.axes import Axes
from matplotlib.figure import Figure

from nmt.files import atomic_path
from nmt.stats import mean_std
from nmt.study import StudyConfig, plan_runs

# One fixed colour per algorithm in every figure.
ALGORITHMS = {"bpe": ("BPE", "#257de0"), "unigram": ("Unigram", "#f47230")}
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def collect_runs(studies: Sequence[StudyConfig]) -> tuple[list[dict[str, Any]], list[str]]:
    """Return the results of all runs of the studies, and the names of runs without any."""
    found: dict[str, dict[str, Any]] = {}
    missing: dict[str, None] = {}
    for study in studies:
        for run in plan_runs(study):
            path = Path(study.results_dir) / f"{run.name}.json"
            if path.exists():
                found[run.name] = json.loads(path.read_text(encoding="utf-8"))
            else:
                missing[run.name] = None
    return sorted(found.values(), key=_order), list(missing)


def table_row(run: dict[str, Any]) -> dict[str, Any]:
    test = run["test"]
    first = run.get("original_grid")
    restarts = [e for e in run["training"]["restarts"] if e["action"] == "restart"]
    return {
        "name": run["name"],
        "tokenizer_name": run["tokenizer_name"],
        "model_type": run["model_type"],
        "vocab_size": run["vocab_size"],
        "dropout": run["dropout"],
        "seed": run["seed"],
        "parameters": run["parameters"],
        "fertility_source": run["fertility_source"],
        "fertility_target": run["fertility_target"],
        "updates": run["updates"],
        "epochs": run["epochs"],
        "length_penalty": run["selection"]["length_penalty"],
        "valid_bleu": run["valid"]["metrics"]["bleu"]["score"],
        "valid_chrf": run["valid"]["metrics"]["chrf"]["score"],
        "test_bleu": test["metrics"]["bleu"]["score"] if test else None,
        "test_chrf": test["metrics"]["chrf"]["score"] if test else None,
        "train_hours": run["training"]["train_seconds"] / 3600,
        "peak_vram_reserved_gib": run["training"]["peak_vram_reserved_gib"],
        "restarts": len(restarts),
        # Only for runs selected again on a longer length penalty grid.
        "first_grid_length_penalty": first and first["selection"]["length_penalty"],
        "first_grid_valid_chrf": first and first["valid"]["metrics"]["chrf"]["score"],
        "first_grid_test_chrf": (
            first["test"]["metrics"]["chrf"]["score"] if first and first["test"] else None
        ),
    }


def aggregate(runs: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Summarize the seeds of each configuration as mean and sample standard deviation."""
    groups: dict[tuple[str, float], list[dict[str, Any]]] = {}
    for row in map(table_row, runs):
        groups.setdefault((row["tokenizer_name"], row["dropout"]), []).append(row)
    summary = []
    for rows in groups.values():
        first = rows[0]
        entry = {key: first[key] for key in ("tokenizer_name", "model_type", "vocab_size")}
        entry["dropout"], entry["seeds"] = first["dropout"], len(rows)
        for key in ("valid_chrf", "valid_bleu", "test_chrf", "test_bleu"):
            values = [row[key] for row in rows if row[key] is not None]
            mean, std = mean_std(values) if values else (None, None)
            entry[f"{key}_mean"], entry[f"{key}_std"] = mean, std
        summary.append(entry)
    return summary


def write_csv(path: Path, runs: Sequence[dict[str, Any]]) -> None:
    rows = [table_row(run) for run in runs]
    with (
        atomic_path(path) as temporary,
        temporary.open("w", encoding="utf-8", newline="") as handle,
    ):
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def markdown_report(runs: Sequence[dict[str, Any]], missing: Sequence[str]) -> str:
    lines = [
        "# Tokenizer study results",
        "",
        "Written by `scripts/make_report.py` from the files in `results/`. Validation is",
        "newsdev2016 and test is newstest2016. The length penalty of each run is chosen on",
        "validation data; the questions and rules are in `research_questions.md`.",
        "",
        "## Runs",
        "",
        "| Tokenizer | Seed | Dropout | Params (M) | Fertility tr / en | Updates | Epochs "
        "| Length penalty | Valid BLEU | Valid chrF++ | Test BLEU | Test chrF++ | Train (h) "
        "| Peak VRAM (GiB) | Restarts | First grid: penalty, valid / test chrF++ |",
        "|---" * 16 + "|",
    ]
    for row in map(table_row, runs):
        cells = [
            row["tokenizer_name"],
            str(row["seed"]),
            f"{row['dropout']:g}",
            f"{row['parameters'] / 1e6:.1f}",
            f"{row['fertility_source']:.3f} / {row['fertility_target']:.3f}",
            f"{row['updates']:,}",
            f"{row['epochs']:.1f}",
            f"{row['length_penalty']:g}",
            _number(row["valid_bleu"]),
            _number(row["valid_chrf"]),
            _number(row["test_bleu"]),
            _number(row["test_chrf"]),
            f"{row['train_hours']:.2f}",
            _number(row["peak_vram_reserved_gib"]),
            str(row["restarts"]),
            _first_grid(row),
        ]
        lines.append(f"| {' | '.join(cells)} |")
    if missing:
        lines += ["", *(f"No results: `{name}`" for name in missing)]
    lines += [
        "",
        "## Configurations",
        "",
        "Mean ± sample standard deviation where a configuration has several seeds.",
        "",
        "| Tokenizer | Seeds | Valid chrF++ | Valid BLEU | Test chrF++ | Test BLEU |",
        "|---|---|---|---|---|---|",
    ]
    for entry in aggregate(runs):
        cells = [entry["tokenizer_name"], str(entry["seeds"])]
        for key in ("valid_chrf", "valid_bleu", "test_chrf", "test_bleu"):
            cell = _number(entry[f"{key}_mean"])
            if entry[f"{key}_std"] is not None:
                cell += f" ± {entry[f'{key}_std']:.2f}"
            cells.append(cell)
        lines.append(f"| {' | '.join(cells)} |")
    lines += ["", "## Best configuration on validation", "", _best_sentence(runs)]
    signatures = {
        metric["name"]: metric["signature"]
        for run in runs
        for metric in run["valid"]["metrics"].values()
    }
    lines += ["", "## Metric signatures", ""]
    lines += [f"- {name}: `{signature}`" for name, signature in sorted(signatures.items())]
    return "\n".join(lines) + "\n"


def write_figures(directory: Path, runs: Sequence[dict[str, Any]]) -> list[Path]:
    directory.mkdir(parents=True, exist_ok=True)
    return [
        _save(_vocabulary_figure(runs), directory / "ablation_chrf_by_vocabulary.png"),
        _save(_curve_figure(runs), directory / "ablation_learning_curves.png"),
    ]


def _order(run: dict[str, Any]) -> tuple:
    return run["model_type"], run["vocab_size"], run["dropout"], run["seed"]


def _number(value: float | None) -> str:
    return "-" if value is None else f"{value:.2f}"


def _first_grid(row: dict[str, Any]) -> str:
    if row["first_grid_length_penalty"] is None:
        return "-"
    return (
        f"{row['first_grid_length_penalty']:g}, {_number(row['first_grid_valid_chrf'])} / "
        f"{_number(row['first_grid_test_chrf'])}"
    )


def _best_sentence(runs: Sequence[dict[str, Any]]) -> str:
    rows = [row for row in map(table_row, runs) if row["seed"] == 1]
    if not rows:
        return "No run with seed 1 has results."
    ranked = sorted(rows, key=lambda row: row["valid_chrf"], reverse=True)
    best = ranked[0]
    text = (
        f"At seed 1, **{best['tokenizer_name']}** has the highest validation chrF++ "
        f"({best['valid_chrf']:.2f})"
    )
    if len(ranked) > 1:
        second = ranked[1]
        text += (
            f", {best['valid_chrf'] - second['valid_chrf']:.2f} above "
            f"{second['tokenizer_name']} ({second['valid_chrf']:.2f})"
        )
    return text + ". A single seed does not show whether this difference is reliable."


def _style(axes: Axes) -> None:
    axes.grid(axis="y", color=GRID, linewidth=0.8)
    axes.set_axisbelow(True)
    axes.spines[["top", "right"]].set_visible(False)
    axes.spines[["left", "bottom"]].set_color(GRID)
    axes.tick_params(colors=MUTED, labelsize=9, length=0)


def _vocabulary_figure(runs: Sequence[dict[str, Any]]) -> Figure:
    figure = Figure(figsize=(8.4, 3.8), layout="constrained")
    panels = figure.subplots(1, 2, sharey=True)
    sizes = sorted({run["vocab_size"] for run in runs})
    summary = aggregate(runs)
    for axes, (split, title) in zip(
        panels, (("valid", "Validation"), ("test", "Test")), strict=True
    ):
        _style(axes)
        axes.set_title(title, color=INK, fontsize=11, loc="left")
        for offset, (kind, (label, colour)) in zip((-0.05, 0.05), ALGORITHMS.items(), strict=True):
            entries = [
                e
                for e in summary
                if e["model_type"] == kind and e[f"{split}_chrf_mean"] is not None
            ]
            if not entries:
                continue
            x = [sizes.index(e["vocab_size"]) + offset for e in entries]
            mean = [e[f"{split}_chrf_mean"] for e in entries]
            spread = [e[f"{split}_chrf_std"] or 0 for e in entries]
            axes.errorbar(
                x,
                mean,
                yerr=spread,
                color=colour,
                label=label,
                linewidth=2,
                marker="o",
                markersize=7,
                markeredgecolor="white",
                capsize=4,
            )
            for run in runs:
                value = table_row(run)[f"{split}_chrf"]
                if run["model_type"] == kind and value is not None and _replicated(runs, run):
                    position = sizes.index(run["vocab_size"]) + 3 * offset
                    axes.scatter(position, value, s=16, facecolors="none", edgecolors=colour)
        axes.set_xticks(range(len(sizes)), [f"{size // 1000}k" for size in sizes])
        axes.set_xlim(-0.4, len(sizes) - 0.6)
        axes.set_xlabel("Vocabulary size", color=MUTED, fontsize=9)
    panels[0].set_ylabel("chrF++", color=MUTED, fontsize=9)
    low, high = panels[0].get_ylim()
    # A minimum span, so that differences of a fraction of a point do not look large.
    margin = max(0.0, 4 - (high - low)) / 2
    panels[0].set_ylim(low - margin, high + margin)
    handles, labels = panels[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside upper right", frameon=False, ncols=2, fontsize=9)
    title = "chrF++ by vocabulary size, seed 1"
    if any(_replicated(runs, run) for run in runs):
        title = "chrF++ by vocabulary size (bars: standard deviation over seeds; circles: seeds)"
    figure.suptitle(
        title,
        color=INK,
        fontsize=10,
        x=0.01,
        ha="left",
    )
    return figure


def _replicated(runs: Sequence[dict[str, Any]], run: dict[str, Any]) -> bool:
    return sum(r["tokenizer_name"] == run["tokenizer_name"] for r in runs) > 1


def _curve_figure(runs: Sequence[dict[str, Any]]) -> Figure:
    sizes = sorted({run["vocab_size"] for run in runs})
    figure = Figure(figsize=(3.2 * len(sizes), 5.4), layout="constrained")
    panels = figure.subplots(2, len(sizes), sharex=True, sharey="row", squeeze=False)
    rows = (("nll", "Validation loss (nats per token)"), ("chrf", "chrF++, 500-sentence subset"))
    for row, (key, label) in enumerate(rows):
        for column, size in enumerate(sizes):
            axes = panels[row][column]
            _style(axes)
            for run in runs:
                if run["vocab_size"] != size or run["seed"] != 1:
                    continue
                name, colour = ALGORITHMS[run["model_type"]]
                curve = run["curve"]["valid"]
                axes.plot(
                    [record["update"] / 1000 for record in curve],
                    [record[key] for record in curve],
                    color=colour,
                    linewidth=2,
                    # The curves often coincide; dashes keep the one underneath visible.
                    linestyle="--" if run["model_type"] == "unigram" else "-",
                    label=name,
                )
            if row == 0:
                axes.set_title(f"{size // 1000}k pieces", color=INK, fontsize=11, loc="left")
            else:
                axes.set_xlabel("Updates (thousands)", color=MUTED, fontsize=9)
        panels[row][0].set_ylabel(label, color=MUTED, fontsize=9)
    handles, labels = panels[0][0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside upper right", frameon=False, ncols=2, fontsize=9)
    # Each tokenizer splits text differently, so a loss per token means something else for each.
    title = "Learning curves, seed 1. Loss per token is not comparable between tokenizers."
    figure.suptitle(title, color=INK, fontsize=10, x=0.01, ha="left")
    return figure


def _save(figure: Figure, path: Path) -> Path:
    with atomic_path(path) as temporary:
        # No software tag: the file then depends only on the data and the library output.
        figure.savefig(temporary, dpi=160, metadata={"Software": None})
    return path
