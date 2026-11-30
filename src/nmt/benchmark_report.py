"""Tables, the quality against latency figure and the RQ4 readings, from benchmark results."""

import csv
from collections.abc import Sequence
from pathlib import Path
from statistics import median
from typing import Any

from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

from nmt.analysis import compare
from nmt.files import atomic_path

Variant = dict[str, Any]

ALPHA = 0.05
# Thresholds fixed in docs/research_questions.md before any benchmark result.
INT8_MARGIN = 0.5
STUDENT_MARGIN = 1.0
STUDENT_LATENCY_RATIO = 0.75
REFERENCE_ENGINE = "ct2-float32"

ENGINE_STYLES = {
    "pytorch-fp32": ("PyTorch fp32", "o"),
    "pytorch-bf16": ("PyTorch bf16", "s"),
    "ct2-float32": ("CTranslate2 float32", "^"),
    "ct2-float16": ("CTranslate2 float16", "v"),
    "ct2-int8": ("CTranslate2 int8", "D"),
    "ct2-int8_float16": ("CTranslate2 int8_float16", "P"),
}
COLOURS = ("#257de0", "#f47230", "#00b894", "#f2a600")
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def model_label(variant: Variant, teacher: str) -> str:
    if variant["model"] == teacher:
        return "teacher 6+6 d512"
    layers = variant["layers"]
    return f"student {layers['encoder']}+{layers['decoder']} d{layers['d_model']}"


def table(variants: Sequence[Variant], teacher: str) -> list[dict[str, Any]]:
    """One flat row per variant, with its difference from the reference."""
    reference = _find(variants, teacher, REFERENCE_ENGINE)
    comparisons = len(variants) - 1
    rows = []
    for variant in variants:
        row = {
            "model": variant["model"],
            "label": model_label(variant, teacher),
            "encoder_layers": variant["layers"]["encoder"],
            "decoder_layers": variant["layers"]["decoder"],
            "d_model": variant["layers"]["d_model"],
            "engine": variant["engine"],
            "compute_type": variant.get("compute_type", variant["engine"].split("-")[-1]),
            "parameters": variant["parameters"],
            "size_mb": variant["size_bytes"] / 1e6,
            "length_penalty": variant["decode"]["length_penalty"],
            "test_chrf": variant["quality"]["metrics"]["chrf"]["score"],
            "test_bleu": variant["quality"]["metrics"]["bleu"]["score"],
            "p50_ms": variant["latency"]["p50_ms"],
            "p95_ms": variant["latency"]["p95_ms"],
            "vram_single_gib": _vram(variant["latency"]),
        }
        for entry in variant["throughput"]:
            size = entry["batch_size"]
            row[f"sentences_per_s_b{size}"] = entry["sentences_per_second"]
            row[f"output_tokens_per_s_b{size}"] = entry["output_tokens_per_second"]
            row[f"vram_gib_b{size}"] = _vram(entry)
        row["torch_peak_reserved_gib"] = variant["torch_peak_reserved_gib"]
        row |= _stability(variant)
        row |= _against(reference, variant, comparisons)
        rows.append(row)
    return rows


def expectations(rows: Sequence[dict[str, Any]], teacher: str) -> dict[str, Any]:
    """Read the three expectations of RQ4 by their stated thresholds."""
    by_key = {(row["model"], row["engine"]): row for row in rows}
    int8 = []
    for row in rows:
        if row["engine"] in ("ct2-int8", "ct2-int8_float16"):
            base = by_key[row["model"], REFERENCE_ENGINE]
            change = row["test_chrf"] - base["test_chrf"]
            int8.append(
                {
                    "model": row["label"],
                    "engine": row["engine"],
                    "chrf_change": change,
                    "within": abs(change) <= INT8_MARGIN,
                }
            )
    students = [
        row for row in rows if row["engine"] == REFERENCE_ENGINE and row["model"] != teacher
    ]
    kept = [
        {
            "model": row["label"],
            "chrf_loss": row["chrf_loss"],
            "latency_ratio": row["latency_ratio"],
            "holds": row["chrf_loss"] < STUDENT_MARGIN
            and row["latency_ratio"] <= STUDENT_LATENCY_RATIO,
        }
        for row in students
        if row["d_model"] == 512 and row["decoder_layers"] in (1, 2)
    ]
    largest = max(students, key=lambda row: row["chrf_loss"])
    return {
        "int8_loses_little": {
            "margin": INT8_MARGIN,
            "variants": int8,
            "holds": all(entry["within"] for entry in int8),
        },
        "shallow_decoders_keep_quality": {
            "margin": STUDENT_MARGIN,
            "latency_ratio": STUDENT_LATENCY_RATIO,
            "students": kept,
        },
        "smallest_loses_most": {
            "largest_loss": largest["label"],
            "losses": {row["label"]: row["chrf_loss"] for row in students},
            "holds": largest["d_model"] == 256,
        },
    }


def resolved_faster(a: dict[str, Any], b: dict[str, Any]) -> bool:
    """Whether the p50 of ``a`` is below that of ``b`` by more than either one's pass range."""
    return b["p50_ms"] - a["p50_ms"] > max(a["p50_range_ms"], b["p50_range_ms"])


def pareto_front(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Variants without a resolvably faster one of at least their quality, fastest first."""
    front = [
        row
        for row in rows
        if not any(
            other["test_chrf"] >= row["test_chrf"] and resolved_faster(other, row) for other in rows
        )
    ]
    return sorted(front, key=lambda r: r["p50_ms"])


def write_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    with (
        atomic_path(path) as temporary,
        temporary.open("w", encoding="utf-8", newline="") as handle,
    ):
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def pareto_figure(path: Path, rows: Sequence[dict[str, Any]]) -> Path:
    """Quality against latency; marker area is proportional to the size of the model files."""
    figure = Figure(figsize=(9.6, 5.4), layout="constrained")
    axes = figure.subplots()
    axes.set_xscale("log")
    axes.grid(color=GRID, linewidth=0.8)
    axes.set_axisbelow(True)
    axes.spines[["top", "right"]].set_visible(False)
    axes.spines[["left", "bottom"]].set_color(GRID)
    axes.tick_params(colors=MUTED, labelsize=9, length=0)

    labels = list(dict.fromkeys(row["label"] for row in rows))
    colours = dict(zip(labels, COLOURS, strict=False))
    largest = max(row["size_mb"] for row in rows)

    def area(size_mb: float) -> float:
        return 260 * size_mb / largest

    for row in pareto_front(rows):
        axes.scatter(
            row["p50_ms"],
            row["test_chrf"],
            s=area(row["size_mb"]) * 2.2 + 60,
            facecolors="none",
            edgecolors=INK,
            linewidths=0.7,
            zorder=3,
        )
    for row in rows:
        axes.hlines(
            row["test_chrf"],
            row["p50_pass_low_ms"],
            row["p50_pass_high_ms"],
            color=colours[row["label"]],
            linewidth=1,
            alpha=0.6,
            zorder=1,
        )
        axes.scatter(
            row["p50_ms"],
            row["test_chrf"],
            s=area(row["size_mb"]),
            marker=ENGINE_STYLES[row["engine"]][1],
            color=colours[row["label"]],
            edgecolors="white",
            linewidths=0.8,
            alpha=0.9,
            zorder=2,
        )
    low, high = min(row["p50_ms"] for row in rows), max(row["p50_ms"] for row in rows)
    for label in labels:
        # Colour is not the only mark of a model: its fastest point carries the name.
        row = min((r for r in rows if r["label"] == label), key=lambda r: r["p50_ms"])
        axes.annotate(
            label,
            (row["p50_ms"], row["test_chrf"]),
            xytext=(0, 12),
            textcoords="offset points",
            ha="center",
            fontsize=8.5,
            color=INK,
        )
    ticks = (1, 2, 3, 5, 7, 10, 15, 20, 30, 50, 70, 100, 150, 200, 300, 500, 1000)
    axes.set_xlim(low / 1.4, high * 1.4)
    axes.margins(y=0.12)
    axes.xaxis.set_major_locator(FixedLocator([t for t in ticks if low / 1.4 <= t <= high * 1.4]))
    axes.xaxis.set_minor_locator(NullLocator())
    axes.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    axes.set_xlabel("p50 latency, one sentence, ms (log scale)", color=INK, fontsize=10)
    axes.set_ylabel("Test chrF++", color=INK, fontsize=10)

    def handle(label: str, marker: str, colour: str, size: float) -> Line2D:
        return Line2D(
            [], [], linestyle="", marker=marker, color=colour, markersize=size, label=label
        )

    models = [handle(label, "o", colours[label], 8) for label in labels]
    engines = [
        handle(name, marker, MUTED, 7)
        for engine, (name, marker) in ENGINE_STYLES.items()
        if any(row["engine"] == engine for row in rows)
    ]
    sizes = sorted({round(min(r["size_mb"] for r in rows)), round(largest)})
    scale = [handle(f"{size} MB", "o", GRID, area(size) ** 0.5) for size in sizes]
    marks = [
        Line2D([], [], color=MUTED, linewidth=1, label="range of the passes"),
        Line2D(
            [],
            [],
            linestyle="",
            marker="o",
            markersize=10,
            markerfacecolor="none",
            markeredgecolor=INK,
            label="not dominated",
        ),
    ]
    options = {"frameon": False, "fontsize": 8.5, "title_fontsize": 9, "alignment": "left"}
    for title, handles, anchor in (
        ("Model", models, 1.0),
        ("Engine", engines, 0.72),
        ("Marker area: size on disk", [*scale, *marks], 0.34),
    ):
        legend = figure.legend(
            handles=handles,
            title=title,
            loc="upper left",
            bbox_to_anchor=(1.0, anchor),
            labelspacing=0.8,
            **options,
        )
        legend.set_in_layout(True)
    with atomic_path(path) as temporary:
        figure.savefig(temporary, dpi=160, bbox_inches="tight", metadata={"Software": None})
    return path


def markdown_benchmark(
    rows: Sequence[dict[str, Any]],
    read: dict[str, Any],
    equivalence: dict[str, Any],
    variants: Sequence[Variant],
    figure: str,
) -> str:
    sections = [
        _header(variants),
        _quality_section(rows, figure),
        _speed_section(rows),
        _stability_section(rows),
        _rq4_section(rows, read),
        _equivalence_section(equivalence, rows),
    ]
    return "\n\n".join("\n".join(section) for section in sections) + "\n"


def _find(variants: Sequence[Variant], model: str, engine: str) -> Variant:
    return next(v for v in variants if v["model"] == model and v["engine"] == engine)


def _vram(entry: dict[str, Any]) -> float | None:
    return entry["gpu"] and entry["gpu"]["peak_vram_gib"]


def _stability(variant: Variant) -> dict[str, Any]:
    """How far repeated timings of one variant lie apart, relative to the reported value."""
    latency = variant["latency"]
    passes = latency["p50_ms_per_pass"]
    gpu = latency["gpu"]
    return {
        "p50_ms_per_pass": " ".join(f"{value:.1f}" for value in passes),
        "p50_pass_low_ms": min(passes),
        "p50_pass_high_ms": max(passes),
        "p50_range_ms": max(passes) - min(passes),
        "p50_pass_spread": (max(passes) - min(passes)) / latency["p50_ms"],
        "throughput_repeat_spread": max(
            (max(entry["seconds"]) - min(entry["seconds"])) / median(entry["seconds"])
            for entry in variant["throughput"]
        ),
        "sm_clock_mhz_median": gpu and gpu["sm_clock_mhz_median"],
    }


def _against(reference: Variant, variant: Variant, comparisons: int) -> dict[str, Any]:
    columns = (
        "chrf_loss",
        "latency_ratio",
        "p50_saved_ms",
        "latency_resolved",
        "chrf_loss_per_10ms_saved",
        "chrf_p",
        "loss_detected",
    )
    if variant is reference:
        return dict.fromkeys(columns)
    result = compare(
        {"name": "reference", "test": reference["quality"]},
        {"name": f"{variant['model']} {variant['engine']}", "test": variant["quality"]},
        "test",
    )
    loss = -result["chrf_delta"]
    saved = reference["latency"]["p50_ms"] - variant["latency"]["p50_ms"]
    ranges = [_stability(v)["p50_range_ms"] for v in (reference, variant)]
    resolved = abs(saved) > max(ranges)
    threshold = ALPHA / comparisons
    values = (
        loss,
        variant["latency"]["p50_ms"] / reference["latency"]["p50_ms"],
        saved,
        resolved,
        # Not defined where nothing is saved, and not given where the saving is within the spread.
        loss / (saved / 10) if saved > 0 and resolved else None,
        result["chrf_p"],
        loss > 0 and result["chrf_p"] < threshold,
    )
    return dict(zip(columns, values, strict=True))


def _table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    lines = [f"| {' | '.join(header)} |", "|---" * len(header) + "|"]
    return lines + [f"| {' | '.join(row)} |" for row in rows]


def _number(value: float | None, digits: int = 2) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def _header(variants: Sequence[Variant]) -> list[str]:
    first = variants[0]
    settings = first["settings"]
    device = first["device"]
    hardware = device["name"] + (f", driver {device['driver']}" if "driver" in device else "")
    libraries = sorted(
        {f"{key} {v[key]}" for v in variants for key in ("torch", "ctranslate2") if key in v}
    )
    batches = ", ".join(str(size) for size in settings["batch_sizes"])
    return [
        "# Export and benchmark",
        "",
        "Written by `scripts/benchmark_report.py` from the files in `results/m7/`. The variants,",
        "the reference and the readings of RQ4 were fixed beforehand in",
        "`research_questions.md`.",
        "",
        f"- Hardware: {hardware}; under WSL2. Software: {', '.join(libraries)}.",
        "- The converter handled the model; no fallback export path was used. Each variant is",
        "  measured in its own process.",
        f"- Compute types reported by CTranslate2: {_compute_types(variants)}.",
        f"- Latency: one sentence at a time, beam {first['decode']['beam_size']}, raw text to "
        f"raw text, {first['latency']['sentences']} validation",
        f"  sentences, {settings['warmup_sentences']} warm-up sentences, "
        f"{first['latency']['passes']} passes, device synchronized.",
        f"- Throughput: the {first['throughput'][0]['sentences']} validation sentences in file "
        f"order at batch sizes {batches},",
        f"  median of {settings['throughput_repeats']} repeats after one warm-up batch.",
        "- VRAM: highest device memory sampled during a phase minus the amount in use before the",
        "  process touched the GPU. Other programs on the machine can disturb it. It includes",
        "  memory that the allocator of an engine keeps from earlier phases.",
        "- Size: the CTranslate2 model directory, or the PyTorch weight file (fp32 weights for",
        "  both PyTorch variants).",
        f'- CTranslate2 runs with `patience={settings["patience"]:g}` (see "Conversion check").',
    ]


def _compute_types(variants: Sequence[Variant]) -> str:
    """What CTranslate2 computes in for each requested type, which can differ from the name."""
    reported = {
        (v["engine"].removeprefix("ct2-"), v["compute_type"])
        for v in variants
        if "compute_type" in v
    }
    if not reported:
        return "none"
    return ", ".join(f"{requested} as {actual}" for requested, actual in sorted(reported))


def _quality_section(rows: Sequence[dict[str, Any]], figure: str) -> list[str]:
    body = [
        [
            row["label"],
            row["engine"],
            f"{row['parameters'] / 1e6:.1f}",
            f"{row['size_mb']:.1f}",
            f"{row['length_penalty']:g}",
            _number(row["test_bleu"]),
            _number(row["test_chrf"]),
            _number(row["p50_ms"], 1),
            _number(row["p95_ms"], 1),
        ]
        for row in rows
    ]
    header = [
        "Model",
        "Engine",
        "Params (M)",
        "Size (MB)",
        "Length penalty",
        "Test BLEU",
        "Test chrF++",
        "p50 (ms)",
        "p95 (ms)",
    ]
    return [
        "## Quality, size and latency",
        "",
        f"![Quality against latency]({figure})",
        "",
        *_table(header, body),
        "",
        "All numbers are also in `results/m7/benchmark.csv`.",
    ]


def _speed_section(rows: Sequence[dict[str, Any]]) -> list[str]:
    sizes = [int(key.rsplit("b", 1)[1]) for key in rows[0] if key.startswith("sentences_per_s_b")]
    header = [
        "Model",
        "Engine",
        *(f"Sent/s, batch {size}" for size in sizes),
        *(f"Tokens/s, batch {size}" for size in sizes),
        "VRAM single (GiB)",
        *(f"VRAM batch {size}" for size in sizes),
    ]
    body = [
        [
            row["label"],
            row["engine"],
            *(_number(row[f"sentences_per_s_b{size}"], 1) for size in sizes),
            *(_number(row[f"output_tokens_per_s_b{size}"], 0) for size in sizes),
            _number(row["vram_single_gib"]),
            *(_number(row[f"vram_gib_b{size}"]) for size in sizes),
        ]
        for row in rows
    ]
    return [
        "## Throughput and memory",
        "",
        "Tokens are generated output pieces.",
        "",
        *_table(header, body),
    ]


def _stability_section(rows: Sequence[dict[str, Any]]) -> list[str]:
    passes = [row["p50_pass_spread"] for row in rows]
    repeats = [row["throughput_repeat_spread"] for row in rows]
    clocks = [row["sm_clock_mhz_median"] for row in rows if row["sm_clock_mhz_median"]]
    lines = [
        "## How stable the timings are",
        "",
        "The GPU clock was not fixed and the machine also drives a desktop. Between the passes",
        f"of one variant, p50 differs by {median(passes):.0%} of its value in the median variant",
        f"and by up to {max(passes):.0%}. Between repeats of a throughput measurement the largest",
        f"difference per variant is {median(repeats):.0%} in the median and up to "
        f"{max(repeats):.0%}.",
    ]
    if clocks:
        lines.append(
            f"The median graphics clock during the latency phase ranges from {min(clocks):.0f} "
            f"to {max(clocks):.0f} MHz."
        )
    lines += [
        "**Latency and throughput differences of this order or smaller are not resolved**, and",
        "variants are not ordered by them. In the figure, a bar spans the p50 of the passes, and",
        "a ring marks a variant for which no variant of at least its chrF++ is resolvably faster.",
        "Throughput is listed without a ranking.",
        "",
    ]
    body = [
        [
            row["label"],
            row["engine"],
            row["p50_ms_per_pass"],
            f"{row['p50_pass_spread']:.0%}",
            f"{row['throughput_repeat_spread']:.0%}",
            _number(row["sm_clock_mhz_median"], 0),
        ]
        for row in rows
    ]
    header = [
        "Model",
        "Engine",
        "p50 per pass (ms)",
        "p50 spread",
        "Largest throughput spread",
        "Median clock (MHz)",
    ]
    return lines + _table(header, body)


def _rq4_section(rows: Sequence[dict[str, Any]], read: dict[str, Any]) -> list[str]:
    threshold = ALPHA / (len(rows) - 1)
    body = [
        [
            row["label"],
            row["engine"],
            f"{row['chrf_loss']:+.2f}",
            _number(row["p50_saved_ms"], 1),
            _number(row["latency_ratio"]),
            "yes" if row["latency_resolved"] else "no",
            _number(row["chrf_loss_per_10ms_saved"], 3),
            "<0.001" if row["chrf_p"] < 0.001 else f"{row['chrf_p']:.3f}",
            "yes" if row["loss_detected"] else "no",
        ]
        for row in rows
        if row["chrf_loss"] is not None
    ]
    header = [
        "Model",
        "Engine",
        "chrF++ lost",
        "p50 saved (ms)",
        "Latency ratio",
        "Latency resolved",
        "chrF++ lost per 10 ms saved",
        "p",
        "Loss detected",
    ]
    int8 = read["int8_loses_little"]
    worst = min(int8["variants"], key=lambda entry: entry["chrf_change"])
    smallest = read["smallest_loses_most"]
    lines = [
        "## RQ4: quality lost per latency saved",
        "",
        "Reference: the teacher in CTranslate2 float32. A negative loss is a gain. A loss counts",
        f"as detected if the paired bootstrap gives p < {ALPHA} / {len(rows) - 1} = "
        f"{threshold:.4f}. The bootstrap does not",
        "cover the randomness of student training (one seed each).",
        "",
        "Each model decodes with its own length penalty. The PyTorch decoder searches longer at",
        "a higher penalty, so latency differences between models are not due to size alone; how",
        "much the penalty contributes, in either engine, was not measured. A latency difference",
        "is resolved if the two p50 values differ by more than the larger range of their passes;",
        "the last measure is given only for resolved savings.",
        "",
        *_table(header, body),
        "",
        "Expectations:",
        "",
        f"- **int8 loses little quality:** {_holds(int8['holds'])}. Largest drop against float32 "
        f"of the same model: {worst['chrf_change']:+.2f} chrF++",
        f"  ({worst['model']}, {worst['engine']}); the margin is {int8['margin']}.",
    ]
    for entry in read["shallow_decoders_keep_quality"]["students"]:
        lines.append(
            f"- **{entry['model']} keeps most of the quality:** {_holds(entry['holds'])}. "
            f"It loses {entry['chrf_loss']:.2f} chrF++ at {entry['latency_ratio']:.2f} times "
            "the reference latency."
        )
    losses = ", ".join(f"{name} {loss:.2f}" for name, loss in smallest["losses"].items())
    lines.append(
        f"- **The 3+3 student loses the most:** {_holds(smallest['holds'])}. "
        f"chrF++ lost in float32: {losses}."
    )
    return lines


def _holds(value: bool) -> str:
    return "holds" if value else "does not hold"


def _equivalence_section(equivalence: dict[str, Any], rows: Sequence[dict[str, Any]]) -> list[str]:
    labels = {row["model"]: row["label"] for row in rows}
    body = [
        [
            labels[model["model"]],
            comparison["setting"].replace("_", " "),
            comparison["quantization"],
            str(comparison["beam_size"]),
            f"{comparison['length_penalty']:g}",
            f"{comparison['patience']:g}",
            f"{comparison['identical']}/{model['sentences']}",
        ]
        for model in equivalence["models"]
        for comparison in model["comparisons"]
    ]
    difference = max(m["max_log_probability_difference"] for m in equivalence["models"])
    blocked = max(m["max_blocked_probability"] for m in equivalence["models"])
    return [
        "## Conversion check",
        "",
        "Output identical to PyTorch fp32 with the same beam size and length penalty, on sampled",
        "validation sentences. The largest difference between the engines in the log-probability",
        f"of a whole output (float32) is {difference:.1e}.",
        "",
        "The two decoders stop a beam search by different rules. PyTorch stops once no open",
        "prefix can beat the worst of its finished hypotheses; CTranslate2 stops after a number",
        "of finished hypotheses set by `patience`. Greedy decoding involves neither rule. The",
        "padding and start tokens are also removed before the softmax in CTranslate2 and after it",
        f"in PyTorch; the model gives them at most {blocked:.1e} on these outputs.",
        "",
        *_table(
            ["Model", "Setting", "Quantization", "Beam", "Length penalty", "Patience", "Identical"],
            body,
        ),
    ]
