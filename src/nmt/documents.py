"""The README, the report and the model card: their templates, tables and derived values.

Paths are relative to the repository root, so call these from there.
"""

import csv
import json
import re
from collections.abc import Callable, Sequence
from pathlib import Path
from statistics import median
from typing import Any

from nmt.analysis import ALPHA
from nmt.files import atomic_path
from nmt.readme import durations_table, load_results, study_runs
from nmt.readme import table as markdown_table
from nmt.render import render, unreferenced_numbers
from nmt.study_report import aggregate

# Output of each template under docs/templates.
DOCUMENTS = {
    "README.md": "README.md",
    "report.md": "docs/report.md",
    "model_card.md": "release/model_card.md",
}
TEMPLATES = Path("docs/templates")

ALIASES = {
    "analysis": "results/analysis.json",
    "errors": "results/error_analysis.json",
    "labels": "docs/error_annotations.json",
    "averaging": "results/averaging/summary.json",
    "averaging_run": "results/averaging/runs/snapshots-unigram_8000-d0.3-s1.json",
    "comet": "results/comet/scores.json",
    "comet_analysis": "results/comet/analysis.json",
    "data": "results/data_stats.json",
    "distill": "results/m6/distill.json",
    "dropout": "results/dropout_selection.json",
    "environment": "results/environment.json",
    "equivalence": "results/m7/equivalence.json",
    "identity": "results/m8/identity.json",
    "iwslt": "results/iwslt14/bpe_10000-d0.3-s1.json",
    "rq4": "results/m7/rq4.json",
    "student": "results/students/kd-6x2-d512-unigram_8000-d0.1-s1.json",
    "students": "results/m6/summary.json",
    "teacher": "results/runs/unigram_8000-d0.3-s1.json",
    "teacher_check": "results/teacher.json",
    "tokenizer_run": "results/runs/bpe_8000-d0.1-s1.json",
    "tokenizers": "results/tokenizer_stats.json",
}
BENCHMARK_ENGINES = {
    "pytorch-fp32": "PyTorch fp32",
    "ct2-float32": "CTranslate2 float32",
    "ct2-int8_float16": "CTranslate2 int8_float16",
}
SERVING_MODES = {
    "fastapi-none": "FastAPI, no batching",
    "fastapi-micro": "FastAPI, micro-batching",
    "triton": "Triton, dynamic batching",
}
TRITON_CONFIG = Path("serving/triton_repo/translator/config.pbtxt")


def read(alias: str) -> Any:
    return json.loads(Path(ALIASES.get(alias, alias)).read_text(encoding="utf-8"))


def _mean_std(entry: dict[str, Any], key: str) -> str:
    mean, std = entry[f"{key}_mean"], entry[f"{key}_std"]
    return f"{mean:.2f}" if entry["seeds"] == 1 else f"{mean:.2f} ± {std:.2f}"


def _p(value: float) -> str:
    return "<0.001" if value < 0.001 else f"{value:.3f}"


def _model_name(label: str) -> str:
    """Short model names: "teacher 6+6" and "student 6+2 d512"."""
    return label.removesuffix(" d512") if label.startswith("teacher") else label


def error_table() -> str:
    rows = [
        [row["category"], row["meaning"], str(row["sentences"]), str(row["major"])]
        for row in read("errors")["categories"]
    ]
    return markdown_table(["Category", "Meaning", "Sentences", "of which major"], rows)


def averaging_table() -> str:
    """The checkpoints of the averaging run; test scores exist only for the two compared."""
    summary = read("averaging")

    def row(label: str, entry: dict[str, Any]) -> list[str]:
        scores = [
            "-" if entry[split] is None else f"{entry[split]['metrics'][metric]['score']:.2f}"
            for split in ("valid", "test")
            for metric in ("bleu", "chrf")
        ]
        return [label, f"{entry['selection']['length_penalty']:g}", *scores]

    rows = []
    for system in summary["systems"]:
        label = "final checkpoint"
        if system["name"] != "final":
            count = len(system["averaged"])
            label = f"average of the last {count}"
            label += " (chosen)" if count == summary["chosen_count"] else ""
        rows.append(row(label, system))
    best = read("averaging_run")
    rows.append(row("best by greedy BLEU (context)", best))
    header = ["Checkpoint of the separate run", "Length penalty", "Valid BLEU", "Valid chrF++"]
    header += ["Test BLEU", "Test chrF++"]
    return markdown_table(header, rows)


def averaging_p_values() -> list[float]:
    """The four p-values of the chosen average against the final checkpoint."""
    comparisons = read("averaging")["comparisons"]
    return [comparisons[s][f"{m}_p"] for s in ("valid", "test") for m in ("chrf", "bleu")]


def _comet_scores() -> dict[str, float]:
    return {entry["system"]: entry["score"] for entry in read("comet")["systems"]}


def system_label(name: str) -> str:
    """A short name: "teacher 6+6", "student 3+3, distilled" or a reference model's id."""
    summary = read("students")
    for row in summary["systems"]:
        if row["system"] == name == summary["teacher"]:
            return f"teacher {row['layers']}"
        if row["system"] == name:
            data = "distilled" if row["data"] == "distilled" else "real data"
            return f"student {row['layers']}, {data}"
    return f"`{name}`"


def systems_table() -> str:
    comet = _comet_scores()
    rows = []
    for row in read("students")["systems"]:
        role = "teacher" if row["system"] == read("students")["teacher"] else "student"
        rows.append(
            [
                f"{role} {row['layers']}, d{row['d_model']}",
                f"{row['parameters'] / 1e6:.1f}",
                "WMT16" if row["data"] == "real" else "WMT16 sources, teacher output",
                f"{row['test_bleu']:.2f}",
                f"{row['test_chrf']:.2f}",
                f"{comet[row['system']]:.4f}",
            ]
        )
    for reference in read("analysis")["references"]:
        rows.append(
            [
                f"`{reference['model_id']}` (reference)",
                "-",
                "pretrained on far more data",
                f"{reference['test']['bleu']['score']:.2f}",
                f"{reference['test']['chrf']['score']:.2f}",
                f"{comet[reference['name']]:.4f}",
            ]
        )
    header = ["System", "Params (M)", "Trained on", "BLEU", "chrF++", "COMET (post-hoc)"]
    return markdown_table(header, rows)


def metric_ranks_table() -> str:
    rows = [
        [
            system_label(row["system"]),
            f"{row['chrf']:.2f} ({row['chrf_rank']})",
            f"{row['bleu']:.2f} ({row['bleu_rank']})",
            f"{row['comet']:.4f} ({row['comet_rank']})",
        ]
        for row in sorted(read("comet_analysis")["systems"], key=lambda r: r["comet_rank"])
    ]
    return markdown_table(["System", "chrF++ (rank)", "BLEU (rank)", "COMET (rank)"], rows)


def comet_distillation_table() -> str:
    rows = []
    for effect in read("comet_analysis")["distilled_against_real"]:
        layers, d_model = effect["student"].split("-d")
        rows.append(
            [
                f"{layers.replace('x', '+')}, d{d_model}",
                f"{effect['chrf_delta']:+.2f} ({_p(effect['chrf_p'])})",
                f"{effect['bleu_delta']:+.2f} ({_p(effect['bleu_p'])})",
                f"{effect['comet_delta']:+.4f} ({_p(effect['comet_p'])})",
            ]
        )
    header = ["Student", "Δ chrF++ (p)", "Δ BLEU (p)", "Δ COMET (p)"]
    return markdown_table(header, rows)


def tokenizer_table() -> str:
    fertility = {r["name"]: r["fertility_source"] for r in read("tokenizers")["tokenizers"]}
    parameters = {
        run["tokenizer_name"]: run["parameters"] for run in study_runs("ablation", "seeds")
    }
    rows = [
        [
            f"`{entry['tokenizer_name']}`",
            str(entry["seeds"]),
            f"{parameters[entry['tokenizer_name']] / 1e6:.1f}",
            f"{fertility[entry['tokenizer_name']]:.3f}",
            _mean_std(entry, "valid_chrf"),
            _mean_std(entry, "test_chrf"),
            _mean_std(entry, "test_bleu"),
        ]
        for entry in aggregate(study_runs("ablation", "seeds"))
    ]
    header = ["Tokenizer", "Seeds", "Params (M)", "Pieces per Turkish word"]
    header += ["Valid chrF++", "Test chrF++", "Test BLEU"]
    return markdown_table(header, rows)


def study_tests_table() -> str:
    questions = read("analysis")["research_questions"]
    named = [(f"Unigram - BPE at {c['vocab_size'] // 1000}k", c) for c in questions["rq1"]]
    for c in questions["rq2"]["comparisons"]:
        kind = c["a"].split("_")[0]
        sizes = [int(c[side].split("_")[1].split("-")[0]) // 1000 for side in ("a", "b")]
        named.append((f"{kind}: {sizes[1]}k - {sizes[0]}k", c))
    rows = [
        [
            name,
            f"{c['chrf_delta']:+.2f}",
            _p(c["chrf_p"]),
            "supported" if c["supported"] else "no difference detected",
            f"{c['bleu_delta']:+.2f}",
            _p(c["bleu_p"]),
        ]
        for name, c in named
    ]
    header = ["Comparison", "Δ chrF++", "p", "Verdict (chrF++)", "Δ BLEU", "p (BLEU)"]
    return markdown_table(header, rows)


def distillation_table() -> str:
    summary = read("students")
    by_data = {(row["layers"], row["d_model"], row["data"]): row for row in summary["systems"]}
    rows = []
    for effect in summary["distilled_against_real"]:
        layers, d_model = effect["student"].split("-d")
        key = (layers.replace("x", "+"), int(d_model))
        distilled, real = by_data[*key, "distilled"], by_data[*key, "real"]
        rows.append(
            [
                f"{key[0]}, d{key[1]}",
                f"{distilled['test_chrf']:.2f}",
                f"{real['test_chrf']:.2f}",
                f"{effect['chrf_delta']:+.2f} ({_p(effect['chrf_p'])})",
                f"{effect['bleu_delta']:+.2f} ({_p(effect['bleu_p'])})",
            ]
        )
    header = ["Student", "chrF++ distilled", "chrF++ real data"]
    header += ["Δ chrF++ (p)", "Δ BLEU (p)"]
    return markdown_table(header, rows)


def benchmark_table() -> str:
    rows = []
    for row in read("rq4")["rows"]:
        if row["engine"] not in BENCHMARK_ENGINES:
            continue
        rows.append(
            [
                _model_name(row["label"]),
                BENCHMARK_ENGINES[row["engine"]],
                f"{row['size_mb']:.0f}",
                f"{row['test_chrf']:.2f}",
                f"{row['test_bleu']:.2f}",
                f"{row['p50_ms']:.0f} ({row['p50_pass_low_ms']:.0f} to "
                f"{row['p50_pass_high_ms']:.0f})",
            ]
        )
    header = ["Model", "Engine", "Size (MB)", "chrF++", "BLEU", "p50 ms (range of passes)"]
    return markdown_table(header, rows)


def rq4_table() -> str:
    rows = [
        [
            _model_name(row["label"]),
            f"{row['chrf_loss']:.2f}",
            f"{row['latency_ratio']:.2f}",
            "yes" if row["latency_resolved"] else "no",
            "-"
            if row["chrf_loss_per_10ms_saved"] is None
            else f"{row['chrf_loss_per_10ms_saved']:.2f}",
        ]
        for row in read("rq4")["rows"]
        if row["engine"] == "ct2-float32" and row["chrf_loss"] is not None
    ]
    header = ["Student (CTranslate2 float32)", "chrF++ lost", "Latency ratio"]
    header += ["Saving resolved", "chrF++ lost per 10 ms saved"]
    return markdown_table(header, rows)


def equivalence_table() -> str:
    labels = {row["model"]: _model_name(row["label"]) for row in read("rq4")["rows"]}
    rows = []
    for model in read("equivalence")["models"]:
        found = {c["setting"]: c for c in model["comparisons"] if c["quantization"] == "float32"}
        total = model["sentences"]
        rows.append(
            [
                labels[model["model"]],
                f"{found['selected']['length_penalty']:g}",
                *(
                    f"{found[name]['identical']}/{total}"
                    for name in (
                        "greedy",
                        "beam_penalty_1",
                        "selected",
                        "selected_default_patience",
                    )
                ),
            ]
        )
    header = ["Model", "Selected penalty", "Greedy", "Beam, penalty 1"]
    header += ["Beam, selected penalty", "Same, default patience"]
    return markdown_table(header, rows)


def _spread(row: dict[str, str], name: str, digits: int) -> str:
    values = [float(row[f"{name}_{part}"]) for part in ("median", "low", "high")]
    return f"{values[0]:.{digits}f} ({values[1]:.{digits}f} to {values[2]:.{digits}f})"


def load_rows() -> list[dict[str, str]]:
    with Path("results/m8/load.csv").open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def serving_table() -> str:
    levels = sorted({int(row["concurrency"]) for row in load_rows()})
    shown = (levels[0], levels[-1])
    rows = [
        [
            row["model"],
            row["concurrency"],
            SERVING_MODES[row["mode"]],
            _spread(row, "rps", 0),
            _spread(row, "p50_ms", 0),
            _spread(row, "p99_ms", 0),
        ]
        for model in ("student", "teacher")
        for level in shown
        for row in load_rows()
        if row["model"] == model and int(row["concurrency"]) == level
    ]
    header = ["Model", "Clients", "Mode", "Requests/s", "p50 (ms)", "p99 (ms)"]
    return markdown_table(header, rows)


def identity_table() -> str:
    identity = read("identity")
    total = identity["sentences"]
    rows = [
        [
            check["model"],
            check["compute_type"],
            SERVING_MODES[entry["mode"]],
            f"{entry['one_by_one']['identical']}/{total}",
            f"{entry['fixed_requests']['identical']}/{total}",
            f"{entry['concurrent']['identical']}/{total}",
        ]
        for check in identity["checks"]
        for entry in check["modes"]
    ]
    header = ["Model", "Compute type", "Mode", "One by one", "Fixed requests", "Concurrent"]
    return markdown_table(header, rows)


def length_table() -> str:
    systems = read("analysis")["length_buckets"]
    header = ["Source words", *(bucket["bucket"] for bucket in systems[0]["buckets"])]
    rows = [["sentences", *(str(b["sentences"]) for b in systems[0]["buckets"])]]
    for system in systems:
        scores = (f"{bucket['chrf']:.2f}" for bucket in system["buckets"])
        rows.append([f"`{system['system']}`", *scores])
    return markdown_table(header, rows)


TABLES: dict[str, Callable[[], str]] = {
    "averaging": averaging_table,
    "benchmark": benchmark_table,
    "errors": error_table,
    "comet_distillation": comet_distillation_table,
    "distillation": distillation_table,
    "durations": durations_table,
    "equivalence": equivalence_table,
    "identity": identity_table,
    "lengths": length_table,
    "metric_ranks": metric_ranks_table,
    "rq4": rq4_table,
    "serving": serving_table,
    "study_tests": study_tests_table,
    "systems": systems_table,
    "tokenizers": tokenizer_table,
}


def comparison(question: str, **wanted: Any) -> dict[str, Any]:
    """One test of RQ1 or RQ2, selected by the values of its fields."""
    found = read("analysis")["research_questions"][question]
    entries = found if question == "rq1" else found["comparisons"]
    (entry,) = [e for e in entries if all(e[key] == value for key, value in wanted.items())]
    return entry


def models_below_target(share: float = 0.95) -> int:
    """Models whose beam output matches PyTorch in less than ``share`` of the sentences."""
    below = 0
    for model in read("equivalence")["models"]:
        (selected,) = [
            c
            for c in model["comparisons"]
            if c["setting"] == "selected" and c["quantization"] == "float32"
        ]
        below += selected["identical_fraction"] < share
    return below


def _identical(setting: str, pick: Callable[[Sequence[int]], int]) -> int:
    return pick(
        [
            c["identical"]
            for model in read("equivalence")["models"]
            for c in model["comparisons"]
            if c["setting"] == setting and c["quantization"] == "float32"
        ]
    )


def _concurrent_matches(pick: Callable[[Sequence[int]], int]) -> int:
    return pick(
        [
            entry["concurrent"]["identical"]
            for check in read("identity")["checks"]
            if check["compute_type"] != "float32"
            for entry in check["modes"]
            if entry["mode"] != "fastapi-none"
        ]
    )


def _load_rps(model: str, mode: str, clients: int) -> float:
    (row,) = [
        r
        for r in load_rows()
        if (r["model"], r["mode"], int(r["concurrency"])) == (model, mode, clients)
    ]
    return float(row["rps_median"])


def _int8_worst() -> float:
    variants = read("rq4")["expectations"]["int8_loses_little"]["variants"]
    return min(entry["chrf_change"] for entry in variants)


def _bleu_drop() -> float:
    changes = read("analysis")["length_penalty_grid"]
    return max(c["original_test_bleu"] - c["test_bleu"] for c in changes)


def _serving_limit(key: str) -> int:
    """A batching limit of the Triton model, which the FastAPI defaults share (tested)."""
    (value,) = re.findall(rf"{key}: (\d+)", TRITON_CONFIG.read_text(encoding="utf-8"))
    return int(value)


def _seed_mean_difference(first: str, second: str) -> float:
    """Test chrF++ of ``second`` minus ``first``, each averaged over its seeds."""
    means = {
        entry["tokenizer_name"]: entry["test_chrf_mean"]
        for entry in aggregate(study_runs("ablation", "seeds"))
    }
    return means[second] - means[first]


def latency_pairs(engine: str) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """For every benchmarked model, its row in ``engine`` and in CTranslate2 float32."""
    rows = {(row["model"], row["engine"]): row for row in read("rq4")["rows"]}
    models = dict.fromkeys(model for model, _ in rows)
    return [(rows[model, engine], rows[model, "ct2-float32"]) for model in models]


def slower_beyond_spread(engine: str) -> int:
    """Models for which ``engine`` has a higher p50 than float32 by more than either range."""
    return sum(
        row["p50_ms"] - base["p50_ms"] > max(row["p50_range_ms"], base["p50_range_ms"])
        for row, base in latency_pairs(engine)
    )


def metric_agreement(first: str, second: str) -> dict[str, Any]:
    """How two metrics order all scored systems."""
    (entry,) = [
        e
        for e in read("comet_analysis")["agreement"]
        if (e["first"], e["second"]) == (first, second)
    ]
    return entry


def comet_effect(student: str) -> dict[str, Any]:
    effects = read("comet_analysis")["distilled_against_real"]
    (entry,) = [e for e in effects if e["student"] == student]
    return entry


def _spread_of_passes(pick: Callable[[list[float]], float]) -> float:
    return pick(sorted(row["p50_pass_spread"] for row in read("rq4")["rows"]))


FACTS: dict[str, Callable[[], Any]] = {
    "unigram32k_chrf": lambda: comparison("rq1", vocab_size=32000)["chrf_delta"],
    "unigram32k_chrf_p": lambda: _p(comparison("rq1", vocab_size=32000)["chrf_p"]),
    "unigram32k_bleu": lambda: comparison("rq1", vocab_size=32000)["bleu_delta"],
    "unigram32k_bleu_p": lambda: _p(comparison("rq1", vocab_size=32000)["bleu_p"]),
    "bpe_16k_32k": lambda: comparison("rq2", a="bpe_16000-d0.1-s1", b="bpe_32000-d0.1-s1")[
        "chrf_delta"
    ],
    "bpe_16k_32k_means": lambda: _seed_mean_difference("bpe_16000", "bpe_32000"),
    "int8_float16_slower": lambda: slower_beyond_spread("ct2-int8_float16"),
    "averaging_smallest_p": lambda: min(averaging_p_values()),
    "significance_level": lambda: ALPHA,
    "scored_systems": lambda: len(read("comet")["systems"]),
    "rank_comet_chrf": lambda: metric_agreement("comet", "chrf")["spearman"],
    "rank_comet_bleu": lambda: metric_agreement("comet", "bleu")["spearman"],
    "rank_chrf_bleu": lambda: metric_agreement("chrf", "bleu")["spearman"],
    "system_pairs": lambda: metric_agreement("comet", "chrf")["pairs"],
    "pairs_comet_chrf": lambda: len(metric_agreement("comet", "chrf")["ordered_differently"]),
    "pairs_comet_bleu": lambda: len(metric_agreement("comet", "bleu")["ordered_differently"]),
    "comet_6x2_delta": lambda: comet_effect("6x2-d512")["comet_delta"],
    "comet_6x2_p": lambda: _p(comet_effect("6x2-d512")["comet_p"]),
    "models_below_target": models_below_target,
    "benchmarked_models": lambda: len(read("equivalence")["models"]),
    "greedy_min": lambda: _identical("greedy", min),
    "selected_min": lambda: _identical("selected", min),
    "selected_max": lambda: _identical("selected", max),
    "equivalence_sentences": lambda: read("equivalence")["models"][0]["sentences"],
    "log_probability_difference": lambda: max(
        m["max_log_probability_difference"] for m in read("equivalence")["models"]
    ),
    "int8_worst": _int8_worst,
    "pass_spread_median": lambda: _spread_of_passes(median),
    "pass_spread_max": lambda: _spread_of_passes(max),
    "concurrent_min": lambda: _concurrent_matches(min),
    "concurrent_max": lambda: _concurrent_matches(max),
    "load_requests": lambda: sum(r["requests"] for f in load_results() for r in f["rows"]),
    "load_failures": lambda: sum(r["failures"] for f in load_results() for r in f["rows"]),
    "load_repeats": lambda: max(f["repeat"] for f in load_results()),
    "rps_student_none_64": lambda: _load_rps("student", "fastapi-none", 64),
    "rps_student_micro_64": lambda: _load_rps("student", "fastapi-micro", 64),
    "rps_student_triton_64": lambda: _load_rps("student", "triton", 64),
    "bleu_drop_longer_grid": _bleu_drop,
    "serving_max_batch": lambda: _serving_limit("max_batch_size"),
    "serving_max_wait_ms": lambda: _serving_limit("max_queue_delay_microseconds") / 1000,
    "training_restarts": lambda: sum(
        entry["action"] == "restart"
        for run in study_runs("dropout", "ablation", "seeds", "teacher", "students", "iwslt14")
        for entry in run["training"]["restarts"]
    ),
}


def render_document(name: str) -> str:
    template = (TEMPLATES / name).read_text(encoding="utf-8")
    return render(template, ALIASES, TABLES, FACTS)


def write_documents() -> list[Path]:
    written = []
    for name, output in DOCUMENTS.items():
        path = Path(output)
        with atomic_path(path) as temporary:
            temporary.write_text(render_document(name), encoding="utf-8")
        written.append(path)
    return written


def broken_links(path: Path, text: str) -> list[str]:
    """Relative link targets of a Markdown document that do not exist."""
    targets = re.findall(r"\]\(([^)\s]+)\)", text)
    return [
        target
        for target in targets
        if "://" not in target and not (path.parent / target.split("#")[0]).exists()
    ]


def check_documents() -> list[str]:
    problems = []
    for name, output in DOCUMENTS.items():
        template = TEMPLATES / name
        problems += [
            f"{template}: states a number itself: {line}"
            for line in unreferenced_numbers(template.read_text(encoding="utf-8"))
        ]
        path = Path(output)
        expected = render_document(name)
        if not path.is_file() or path.read_text(encoding="utf-8") != expected:
            problems.append(f"{path}: differs from its template filled from the results")
        problems += [f"{path}: broken link {t}" for t in broken_links(path, expected)]
    return problems
