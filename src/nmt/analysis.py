"""Answer the research questions of the tokenizer study from its results files.

The rules implemented here are the ones fixed in ``docs/research_questions.md``.
"""

import itertools
import random
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from nmt.evaluate import paired_bootstrap, score
from nmt.files import read_lines, sha256_file
from nmt.stats import mean_std, pooled_std, spearman, spearman_p_value

Run = dict[str, Any]

ALGORITHMS = ("bpe", "unigram")
BUCKETS = ((1, 10, "1-10"), (11, 20, "11-20"), (21, 30, "21-30"), (31, 40, "31-40"))
LONGEST_BUCKET = "41+"
ALPHA = 0.05
# Validation chrF++ a candidate needs above the planned teacher to replace it.
TEACHER_MARGIN = 0.5


def analyse(
    runs: Sequence[Run],
    replicas: Sequence[Run],
    references: Sequence[Run],
    check: dict[str, Any] | None = None,
    candidates: Sequence[Run] = (),
) -> dict[str, Any]:
    """Combine the seed-1 runs, the runs with further seeds and the reference systems.

    ``check`` is a later teacher check and ``candidates`` the runs it considered.
    """
    seed_one = [run for run in runs if run["seed"] == 1]
    everything = [*runs, *replicas]
    # The configurations that were given further seeds, ranked as they stand now.
    repeated = {run["tokenizer_name"] for run in replicas}
    top = top_configurations([run for run in seed_one if run["tokenizer_name"] in repeated], 2)
    if len(top) < 2:
        raise ValueError("two configurations with further seeds are needed")
    seeds = [_seed_summary(everything, name) for name in top]
    noise = pooled_std([entry["test_chrf_std"] for entry in seeds])
    first, second = (_find(seed_one, name) for name in top)
    teacher = select_teacher(everything, top)
    final = check["teacher"] if check else teacher["run"]
    systems = [_by_name([*everything, *candidates], final), *references]
    return {
        "top_two": top,
        "top_two_on_validation": top_configurations(seed_one, 2),
        "length_penalty_grid": [
            _grid_change(run)
            for run in sorted(everything, key=lambda r: (*_size_order(r), r["seed"]))
            if "original_grid" in run
        ],
        "seeds": seeds,
        "seed_noise": noise,
        "top_two_comparison": {split: compare(first, second, split) for split in ("valid", "test")},
        "research_questions": research_questions(seed_one, noise),
        "teacher": teacher,
        "teacher_check": check,
        "final_teacher": final,
        "loss_minima": [_loss_minimum(run) for run in sorted(seed_one, key=_size_order)],
        "references": [
            {key: system[key] for key in ("name", "model_id", "revision", "license")}
            | {split: system[split]["metrics"] for split in ("valid", "test")}
            for system in references
        ],
        "length_buckets": [
            {"system": system["name"], "buckets": length_buckets(system, "test")}
            for system in systems
        ],
    }


def top_configurations(runs: Sequence[Run], count: int) -> list[str]:
    """Return the tokenizers with the highest validation chrF++ at seed 1."""
    ranked = sorted(
        (run for run in runs if run["seed"] == 1),
        key=lambda run: _metric(run, "valid", "chrf"),
        reverse=True,
    )
    return [run["tokenizer_name"] for run in ranked[:count]]


def select_teacher(runs: Sequence[Run], candidates: Sequence[str]) -> dict[str, Any]:
    """Best mean validation chrF++ among the candidates, then its best seed on validation."""
    means = {
        name: mean_std([_metric(r, "valid", "chrf") for r in runs if r["tokenizer_name"] == name])[
            0
        ]
        for name in candidates
    }
    configuration = max(means, key=means.__getitem__)
    best = max(
        (run for run in runs if run["tokenizer_name"] == configuration),
        key=lambda run: _metric(run, "valid", "chrf"),
    )
    return {
        "configuration": configuration,
        "run": best["name"],
        "valid_chrf_means": means,
        "valid_chrf": _metric(best, "valid", "chrf"),
        "test_chrf": _metric(best, "test", "chrf"),
        "test_bleu": _metric(best, "test", "bleu"),
    }


def select_dropout(runs: Sequence[Run], window: int, min_improvement: float) -> dict[str, Any]:
    """Choose dropout by validation chrF++ and decide whether the update budget grows.

    It grows if, in the chosen run, the best validation loss of the last ``window`` updates is
    more than ``min_improvement`` (relative) below the best loss before them.
    """
    if len({run["updates"] for run in runs}) != 1:
        raise ValueError("the candidates were trained for different numbers of updates")
    candidates = []
    for run in sorted(runs, key=lambda r: r["dropout"]):
        start = run["updates"] - window
        curve = run["curve"]["valid"]
        before = min(r["nll"] for r in curve if r["update"] <= start)
        last = min(r["nll"] for r in curve if r["update"] > start)
        first = run.get("original_grid")
        candidates.append(
            {
                "run": run["name"],
                "dropout": run["dropout"],
                "length_penalty": run["selection"]["length_penalty"],
                "original_length_penalty": first and first["selection"]["length_penalty"],
                "original_valid_chrf": first and _metric(first, "valid", "chrf"),
                "valid_chrf": _metric(run, "valid", "chrf"),
                "valid_bleu": _metric(run, "valid", "bleu"),
                "best_nll_before_window": before,
                "best_nll_in_window": last,
                "relative_improvement": (before - last) / before,
            }
        )
    # The first of equal scores is kept, which is the smaller dropout.
    chosen = max(candidates, key=lambda c: c["valid_chrf"])
    return {
        "chosen_dropout": chosen["dropout"],
        "chosen_run": chosen["run"],
        "updates": runs[0]["updates"],
        "window_updates": window,
        "min_improvement": min_improvement,
        "extend_budget": chosen["relative_improvement"] > min_improvement,
        "candidates": candidates,
    }


def teacher_check(baseline: Run, candidate: Run, margin: float = TEACHER_MARGIN) -> dict[str, Any]:
    """The candidate replaces the baseline if it is at least ``margin`` higher on validation."""
    grids = [
        [row["length_penalty"] for row in run["selection"]["grid"]]
        for run in (baseline, candidate)
        if "grid" in run["selection"]
    ]
    if len(grids) == 2 and grids[0] != grids[1]:
        raise ValueError("the runs were selected on different length penalty grids")
    values = [_metric(run, "valid", "chrf") for run in (baseline, candidate)]
    difference = values[1] - values[0]
    # The tolerance admits a gain that equals the margin up to rounding.
    chosen = candidate if difference >= margin - 1e-9 else baseline
    return {
        "margin_required": margin,
        "baseline": baseline["name"],
        "baseline_valid_chrf": values[0],
        "candidate": candidate["name"],
        "candidate_valid_chrf": values[1],
        "difference": difference,
        "teacher": chosen["name"],
    }


def compare(a: Run, b: Run, split: str) -> dict[str, Any]:
    """Paired bootstrap of the stored outputs of two runs; deltas are ``b`` minus ``a``."""
    references = _checked_lines(a[split], "reference")
    if a[split]["reference_sha256"] != b[split]["reference_sha256"]:
        raise ValueError(f"{a['name']} and {b['name']} were scored against different references")
    outputs = [_checked_lines(run[split], "hypotheses") for run in (a, b)]
    result = paired_bootstrap(outputs[0], outputs[1], references)
    comparison: dict[str, Any] = {"a": a["name"], "b": b["name"], "split": split}
    for metric in ("chrf", "bleu"):
        measured = result[metric]
        for run, key in ((a, "baseline"), (b, "system")):
            if abs(measured[key] - _metric(run, split, metric)) > 1e-6:
                raise ValueError(f"{run['name']}: stored {metric} does not match its output")
        comparison[f"{metric}_a"] = measured["baseline"]
        comparison[f"{metric}_b"] = measured["system"]
        comparison[f"{metric}_delta"] = measured["system"] - measured["baseline"]
        comparison[f"{metric}_p"] = measured["p_value"]
        comparison[f"{metric}_signature"] = measured["signature"]
    return comparison


def verdict(delta: float, p: float, threshold: float, noise: float) -> dict[str, Any]:
    """Supported only if the test passes and the difference exceeds twice the seed noise."""
    return {
        "threshold": threshold,
        "noise": noise,
        "supported": p < threshold and abs(delta) > 2 * noise,
    }


def research_questions(runs: Sequence[Run], noise: float) -> dict[str, Any]:
    by_config = {(run["model_type"], run["vocab_size"]): run for run in runs if run["seed"] == 1}
    sizes = sorted({size for _, size in by_config})

    def judged(a: Run, b: Run, threshold: float) -> dict[str, Any]:
        result = compare(a, b, "test")
        return result | verdict(result["chrf_delta"], result["chrf_p"], threshold, noise)

    rq1 = [
        {"vocab_size": size}
        | judged(by_config["bpe", size], by_config["unigram", size], ALPHA / len(sizes))
        for size in sizes
    ]
    pairs = [(sizes[0], sizes[1]), (sizes[1], sizes[2]), (sizes[0], sizes[2])]
    comparisons = [
        {"model_type": kind, "smaller": small, "larger": large}
        | judged(
            by_config[kind, small], by_config[kind, large], ALPHA / (len(pairs) * len(ALGORITHMS))
        )
        for kind in ALGORITHMS
        for small, large in pairs
    ]
    ranking, ranking_valid = (
        {
            kind: sorted(
                sizes, key=lambda s: _metric(by_config[kind, s], split, "chrf"), reverse=True
            )
            for kind in ALGORITHMS
        }
        for split in ("test", "valid")
    )
    ordered = [by_config[kind, size] for kind in ALGORITHMS for size in sizes]
    fertility = [run["fertility_source"] for run in ordered]
    rq3 = {}
    for split in ("test", "valid"):
        values = [_metric(run, split, "chrf") for run in ordered]
        rq3[split] = {
            "n": len(ordered),
            "rho": spearman(fertility, values),
            "p": spearman_p_value(fertility, values),
        }
    rq3["points"] = [
        {
            "tokenizer": run["tokenizer_name"],
            "fertility_source": run["fertility_source"],
            "valid_chrf": _metric(run, "valid", "chrf"),
            "test_chrf": _metric(run, "test", "chrf"),
        }
        for run in ordered
    ]
    return {
        "rq1": rq1,
        "rq2": {
            "comparisons": comparisons,
            "ranking": ranking,
            "consistent": ranking["bpe"] == ranking["unigram"],
            "ranking_valid": ranking_valid,
        },
        "rq3": rq3,
    }


def bucket_label(words: int) -> str:
    for low, high, label in BUCKETS:
        if low <= words <= high:
            return label
    return LONGEST_BUCKET


def length_buckets(run: Run, split: str) -> list[dict[str, Any]]:
    """Score the sentences of each source length range as their own corpus."""
    sources = _checked_lines(run[split], "source")
    references = _checked_lines(run[split], "reference")
    hypotheses = _checked_lines(run[split], "hypotheses")
    labels = [bucket_label(len(line.split())) for line in sources]
    rows = []
    for label in [*(b[2] for b in BUCKETS), LONGEST_BUCKET]:
        chosen = [i for i, found in enumerate(labels) if found == label]
        row: dict[str, Any] = {"bucket": label, "sentences": len(chosen)}
        if chosen:
            metrics = score([hypotheses[i] for i in chosen], [references[i] for i in chosen])
            row |= {key: metrics[key]["score"] for key in ("bleu", "chrf")}
        else:
            row |= {"bleu": None, "chrf": None}
        rows.append(row)
    return rows


def sample_sentences(run: Run, split: str, count: int, seed: int) -> list[dict[str, Any]]:
    """Draw sentences of a run for reading, in file order, with their 1-based line numbers."""
    texts = {key: _checked_lines(run[split], key) for key in ("source", "reference", "hypotheses")}
    total = len(texts["source"])
    chosen = sorted(random.Random(seed).sample(range(total), min(count, total)))
    return [
        {
            "line": index + 1,
            "source": texts["source"][index],
            "reference": texts["reference"][index],
            "hypothesis": texts["hypotheses"][index],
        }
        for index in chosen
    ]


def _checked_lines(scored: dict[str, Any], key: str) -> list[str]:
    path = Path(scored[key])
    if sha256_file(path) != scored[f"{key}_sha256"]:
        raise ValueError(f"{path} does not match the checksum in the results")
    return read_lines(path)


def _size_order(run: Run) -> tuple[str, int]:
    return run["model_type"], run["vocab_size"]


def _loss_minimum(run: Run) -> dict[str, Any]:
    curve = run["curve"]["valid"]
    best = min(curve, key=lambda record: record["nll"])
    return {
        "tokenizer": run["tokenizer_name"],
        "update": best["update"],
        "nll": best["nll"],
        "final_update": curve[-1]["update"],
        "final_nll": curve[-1]["nll"],
    }


def _grid_change(run: Run) -> dict[str, Any]:
    first = run["original_grid"]
    change = {
        "run": run["name"],
        "original_penalty": first["selection"]["length_penalty"],
        "penalty": run["selection"]["length_penalty"],
        "at_grid_edge": run["selection"]["at_grid_edge"],
    }
    for split, metric in itertools.product(("valid", "test"), ("chrf", "bleu")):
        change[f"original_{split}_{metric}"] = first[split] and _metric(first, split, metric)
        change[f"{split}_{metric}"] = run[split] and _metric(run, split, metric)
    return change


def _metric(run: Run, split: str, metric: str) -> float:
    return run[split]["metrics"][metric]["score"]


def _find(runs: Sequence[Run], tokenizer: str) -> Run:
    return next(run for run in runs if run["tokenizer_name"] == tokenizer)


def _by_name(runs: Sequence[Run], name: str) -> Run:
    return next(run for run in runs if run["name"] == name)


def _seed_summary(runs: Sequence[Run], tokenizer: str) -> dict[str, Any]:
    chosen = sorted(
        (run for run in runs if run["tokenizer_name"] == tokenizer), key=lambda r: r["seed"]
    )
    summary: dict[str, Any] = {
        "configuration": tokenizer,
        "seeds": len(chosen),
        "runs": [run["name"] for run in chosen],
    }
    for split in ("valid", "test"):
        for metric in ("chrf", "bleu"):
            mean, std = mean_std([_metric(run, split, metric) for run in chosen])
            summary[f"{split}_{metric}_mean"], summary[f"{split}_{metric}_std"] = mean, std
    return summary


def markdown_analysis(result: dict[str, Any]) -> str:
    sections = [
        _intro(),
        _seeds_section(result),
        _rq1_section(result),
        _rq2_section(result),
        _rq3_section(result),
        _answers_section(result),
        _metrics_section(result),
        _loss_section(result),
        _grid_section(result),
        _teacher_section(result),
        _reference_section(result),
        _length_section(result),
    ]
    return "\n\n".join("\n".join(section) for section in sections if section) + "\n"


def _table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    lines = [f"| {' | '.join(header)} |", "|---" * len(header) + "|"]
    return lines + [f"| {' | '.join(row)} |" for row in rows]


def _p(value: float) -> str:
    return "<0.001" if value < 0.001 else f"{value:.3f}"


def _size(size: int) -> str:
    return f"{size // 1000}k"


def _judgement(row: dict[str, Any]) -> str:
    return "supported" if row["supported"] else "no difference detected"


def _intro() -> list[str]:
    return [
        "# Tokenizer study: analysis",
        "",
        "Written by `scripts/analyze.py` from the files in `results/`. The questions, tests and",
        "decision rules were fixed beforehand in `research_questions.md`.",
    ]


def _seeds_section(result: dict[str, Any]) -> list[str]:
    rows = [
        [
            entry["configuration"],
            str(entry["seeds"]),
            *(
                f"{entry[f'{key}_mean']:.2f} ± {entry[f'{key}_std']:.2f}"
                for key in ("valid_chrf", "valid_bleu", "test_chrf", "test_bleu")
            ),
        ]
        for entry in result["seeds"]
    ]
    noise = result["seed_noise"]
    comparisons = [
        [
            split,
            f"{c['chrf_delta']:+.2f}",
            _p(c["chrf_p"]),
            f"{c['bleu_delta']:+.2f}",
            _p(c["bleu_p"]),
        ]
        for split, c in result["top_two_comparison"].items()
    ]
    first, second = result["top_two"]
    current = result["top_two_on_validation"]
    note = []
    if set(current) != set(result["top_two"]):
        note = [
            "",
            f"With the current length penalty choice the two highest at seed 1 are `{current[0]}`",
            f"and `{current[1]}`; no further seeds were trained to follow that change.",
        ]
    return [
        "## Replicated configurations",
        "",
        f"`{first}` and `{second}` were given further seeds, having had the highest validation",
        "chrF++ at seed 1 when that choice was made. Values are mean ± sample standard",
        "deviation.",
        *note,
        "",
        *_table(
            ["Configuration", "Seeds", "Valid chrF++", "Valid BLEU", "Test chrF++", "Test BLEU"],
            rows,
        ),
        "",
        f"Seed noise on test chrF++: s = {noise:.2f}. A difference is called supported only if",
        f"its bootstrap p-value is below the threshold and it exceeds 2s = {2 * noise:.2f}.",
        "",
        f"Paired bootstrap of the seed-1 outputs, `{second}` minus `{first}`:",
        "",
        *_table(["Split", "Δ chrF++", "p", "Δ BLEU", "p"], comparisons),
    ]


def _rq1_section(result: dict[str, Any]) -> list[str]:
    rows = result["research_questions"]["rq1"]
    table = [
        [
            _size(row["vocab_size"]),
            f"{row['chrf_a']:.2f}",
            f"{row['chrf_b']:.2f}",
            f"{row['chrf_delta']:+.2f}",
            _p(row["chrf_p"]),
            _judgement(row),
        ]
        for row in rows
    ]
    return [
        "## RQ1: Unigram against BPE at equal vocabulary size",
        "",
        f"Test set, seed 1, threshold p < {rows[0]['threshold']:.4f}.",
        "",
        *_table(
            ["Vocabulary", "BPE chrF++", "Unigram chrF++", "Δ (Unigram - BPE)", "p", "Verdict"],
            table,
        ),
    ]


def _rq2_section(result: dict[str, Any]) -> list[str]:
    rq2 = result["research_questions"]["rq2"]
    table = [
        [
            row["model_type"],
            f"{_size(row['smaller'])} → {_size(row['larger'])}",
            f"{row['chrf_a']:.2f} → {row['chrf_b']:.2f}",
            f"{row['chrf_delta']:+.2f}",
            _p(row["chrf_p"]),
            _judgement(row),
        ]
        for row in rq2["comparisons"]
    ]
    rankings = [
        f"- {kind}: {' > '.join(_size(size) for size in sizes)}"
        for kind, sizes in rq2["ranking"].items()
    ]
    same = "the same order" if rq2["consistent"] else "different orders"
    on_validation = "; ".join(
        f"{kind}: {' > '.join(_size(size) for size in sizes)}"
        for kind, sizes in rq2["ranking_valid"].items()
    )
    return [
        "## RQ2: vocabulary size",
        "",
        f"Test set, seed 1, threshold p < {rq2['comparisons'][0]['threshold']:.4f}.",
        "",
        *_table(["Algorithm", "Sizes", "chrF++", "Δ", "p", "Verdict"], table),
        "",
        "Sizes ranked by test chrF++:",
        "",
        *rankings,
        "",
        f"The two algorithms rank the sizes in {same}. On validation the orders are",
        f"{on_validation}. An order between sizes whose difference is not supported",
        "carries no weight.",
    ]


def _rq3_section(result: dict[str, Any]) -> list[str]:
    rq3 = result["research_questions"]["rq3"]
    points = [
        [
            point["tokenizer"],
            f"{point['fertility_source']:.3f}",
            f"{point['valid_chrf']:.2f}",
            f"{point['test_chrf']:.2f}",
        ]
        for point in rq3["points"]
    ]
    correlations = [
        [split, str(rq3[split]["n"]), f"{rq3[split]['rho']:+.2f}", _p(rq3[split]["p"])]
        for split in ("test", "valid")
    ]
    return [
        "## RQ3: source-side fertility and chrF++",
        "",
        *_table(["Tokenizer", "Source fertility", "Valid chrF++", "Test chrF++"], points),
        "",
        "Spearman rank correlation with a two-sided exact permutation test:",
        "",
        *_table(["Split", "n", "rho", "p"], correlations),
    ]


def _answers_section(result: dict[str, Any]) -> list[str]:
    questions = result["research_questions"]
    return [
        "## What the data answer",
        "",
        f"- **RQ1.** {_answer_rq1(questions['rq1'])} Each of these comparisons uses one seed",
        f"  per configuration, and `s` was estimated on {' and '.join(result['top_two'])},",
        "  not on every size compared.",
        f"- **RQ2.** {_answer_rq2(questions['rq2'])}",
        f"- **RQ3.** {_answer_rq3(questions['rq3'])}",
        "",
        "Expectations written before the results:",
        "",
        f"- No significant BPE/Unigram difference: {_expectation_one(questions['rq1'])}",
        "- Quality improves with vocabulary size at least up to 16k: "
        f"{_expectation_two(questions['rq2'])}",
        "",
        "Limits: one training corpus, one seed for most configurations, and a seed noise",
        "estimate from two configurations only. The bootstrap covers the choice of test",
        "sentences, not the randomness of training.",
    ]


def _answer_rq1(rows: Sequence[dict[str, Any]]) -> str:
    supported = [row for row in rows if row["supported"]]
    if not supported:
        return (
            "No difference between Unigram and BPE was detected at any size. This does not show "
            f"that they are equivalent: differences up to about {2 * rows[0]['noise']:.2f} chrF++ "
            "cannot be told apart from seed noise here."
        )
    found = ", ".join(
        f"{'Unigram' if row['chrf_delta'] > 0 else 'BPE'} higher at {_size(row['vocab_size'])} "
        f"by {abs(row['chrf_delta']):.2f}"
        for row in supported
    )
    rest = len(rows) - len(supported)
    tail = f" No difference was detected at the other {rest} size(s)." if rest else ""
    return f"Supported differences: {found}.{tail}"


def _answer_rq2(rq2: dict[str, Any]) -> str:
    supported = [row for row in rq2["comparisons"] if row["supported"]]
    same_on_validation = rq2["ranking_valid"]["bpe"] == rq2["ranking_valid"]["unigram"]
    order = (
        f"The algorithms rank the sizes {_alike(rq2['consistent'])} on test and "
        f"{_alike(same_on_validation)} on validation"
    )
    if not supported:
        return f"No effect of vocabulary size was detected in any of the six tests. {order}."
    found = ", ".join(
        f"{row['model_type']} {_size(row['smaller'])} → {_size(row['larger'])} "
        f"({row['chrf_delta']:+.2f})"
        for row in supported
    )
    return (
        f"Supported differences in {len(supported)} of {len(rq2['comparisons'])} tests: "
        f"{found}. {order}."
    )


def _alike(same: bool) -> str:
    return "alike" if same else "differently"


def _answer_rq3(rq3: dict[str, Any]) -> str:
    test = rq3["test"]
    numbers = f"rho = {test['rho']:+.2f}, p = {_p(test['p'])}, n = {test['n']}"
    if test["p"] >= ALPHA:
        return (
            f"No rank correlation between source fertility and test chrF++ was detected "
            f"({numbers}). With six points the test has little power."
        )
    return (
        f"Source fertility and test chrF++ are rank correlated ({numbers}). Fertility moves with "
        "vocabulary size, so this cannot be attributed to fertility itself."
    )


def _expectation_one(rows: Sequence[dict[str, Any]]) -> str:
    if any(row["supported"] for row in rows):
        return "contradicted at one or more sizes."
    return "not contradicted; no difference was detected."


def _expectation_two(rq2: dict[str, Any]) -> str:
    steps = [r for r in rq2["comparisons"] if (r["smaller"], r["larger"]) == (8000, 16000)]
    parts = [
        f"{row['model_type']} {row['chrf_delta']:+.2f} from 8k to 16k ({_judgement(row)})"
        for row in steps
    ]
    return "; ".join(parts) + "."


def _metrics_section(result: dict[str, Any]) -> list[str]:
    questions = result["research_questions"]
    comparisons = [
        (f"Unigram - BPE at {_size(row['vocab_size'])}", row) for row in questions["rq1"]
    ] + [
        (f"{row['model_type']} {_size(row['smaller'])} → {_size(row['larger'])}", row)
        for row in questions["rq2"]["comparisons"]
    ]
    table = [
        [
            label,
            f"{row['chrf_delta']:+.2f}",
            _p(row["chrf_p"]),
            f"{row['bleu_delta']:+.2f}",
            _p(row["bleu_p"]),
        ]
        for label, row in comparisons
    ]
    supported = [(label, row) for label, row in comparisons if row["supported"]]
    agreeing = [
        label
        for label, row in supported
        if row["bleu_p"] < row["threshold"] and row["bleu_delta"] * row["chrf_delta"] > 0
    ]
    others = [label for label, _ in supported if label not in agreeing]
    summary = "No difference is supported on chrF++."
    if supported:
        summary = (
            f"Of the {len(supported)} differences supported on chrF++, BLEU shows the same "
            f"direction below the same threshold for {len(agreeing)}"
            f"{': ' + ', '.join(agreeing) if agreeing else ''}."
        )
        if others:
            summary += f" It does not for: {', '.join(others)}."
    return [
        "## chrF++ and BLEU",
        "",
        "The verdicts above use chrF++, as planned. The same test-set comparisons on BLEU, for",
        "comparison only:",
        "",
        *_table(["Comparison", "Δ chrF++", "p", "Δ BLEU", "p"], table),
        "",
        summary,
        "",
        "chrF++ matches characters and short word n-grams and weights recall above precision;",
        "BLEU matches whole words and counts precision. A difference seen by one metric only",
        "is weaker evidence about translation quality than one seen by both.",
    ]


def _loss_section(result: dict[str, Any]) -> list[str]:
    rows = [
        [
            row["tokenizer"],
            f"{row['update']:,}",
            f"{row['nll']:.3f}",
            f"{row['final_nll']:.3f}",
        ]
        for row in result["loss_minima"]
    ]
    final = f"{result['loss_minima'][0]['final_update']:,}"
    return [
        "## Validation loss during training",
        "",
        "Seed 1. The loss is the negative log-likelihood per target token and can only be",
        "compared within one tokenizer. Dropout was chosen on one configuration, so where the",
        "loss rises again before the end, the comparison of sizes depends on that choice.",
        "",
        *_table(["Tokenizer", "Lowest at update", "Lowest loss", f"Loss at {final}"], rows),
    ]


def _grid_section(result: dict[str, Any]) -> list[str]:
    changes = result["length_penalty_grid"]
    if not changes:
        return []

    def number(value: float | None) -> str:
        return "-" if value is None else f"{value:.2f}"

    rows = [
        [
            row["run"],
            f"{row['original_penalty']:g} → {row['penalty']:g}"
            + (" (end of grid)" if row["at_grid_edge"] else ""),
            f"{number(row['original_valid_chrf'])} → {number(row['valid_chrf'])}",
            f"{number(row['original_test_chrf'])} → {number(row['test_chrf'])}",
            f"{number(row['original_test_bleu'])} → {number(row['test_bleu'])}",
        ]
        for row in changes
    ]
    return [
        "## Length penalty grid",
        "",
        "The grid was extended upward after most runs chose its end (see the plan). Every",
        "number above uses the extended grid; the change from the first grid was:",
        "",
        *_table(
            ["Run", "Length penalty", "Valid chrF++", "Test chrF++", "Test BLEU"],
            rows,
        ),
        "",
        "The penalty is chosen by chrF++, so test BLEU can fall where chrF++ rises.",
    ]


def _teacher_section(result: dict[str, Any]) -> list[str]:
    teacher = result["teacher"]
    means = ", ".join(f"{name} {value:.2f}" for name, value in teacher["valid_chrf_means"].items())
    first, second = teacher["valid_chrf_means"].values()
    closeness = []
    if abs(first - second) < result["seed_noise"]:
        closeness = [
            "",
            f"The two means differ by {abs(first - second):.2f}, less than the seed noise: the",
            "rule decides, but the data do not prefer one configuration.",
        ]
    role = "the teacher"
    if result["teacher_check"] is not None:
        role = "the teacher by the rule of the study, before the check below"
    return [
        "## Teacher for distillation",
        "",
        f"Configuration `{teacher['configuration']}` has the higher mean validation chrF++ over",
        f"seeds ({means}). Its best seed on validation is {role}: `{teacher['run']}`",
        f"(validation chrF++ {teacher['valid_chrf']:.2f}; test chrF++ {teacher['test_chrf']:.2f},",
        f"test BLEU {teacher['test_bleu']:.2f}). Test scores played no part in this choice.",
        *closeness,
        *_check_lines(result["teacher_check"]),
    ]


def _check_lines(check: dict[str, Any] | None) -> list[str]:
    if check is None:
        return []
    return [
        "",
        "**Teacher check** (planned separately, before the run it concerns):",
        f"`{check['candidate']}` reached validation chrF++ {check['candidate_valid_chrf']:.2f}",
        f"against {check['baseline_valid_chrf']:.2f} for `{check['baseline']}`, a difference of",
        f"{check['difference']:+.2f} where at least {check['margin_required']:g} was required.",
        f"**The teacher is `{check['teacher']}`.**",
    ]


def _reference_section(result: dict[str, Any]) -> list[str]:
    if not result["references"]:
        return ["## Reference systems", "", "No reference system results are available."]
    rows = [
        [
            system["name"],
            f"`{system['model_id']}`",
            system["license"],
            *(
                f"{system[split][metric]['score']:.2f}"
                for split in ("valid", "test")
                for metric in ("bleu", "chrf")
            ),
        ]
        for system in result["references"]
    ]
    header = ["System", "Model", "License", "Valid BLEU", "Valid chrF++", "Test BLEU"]
    return [
        "## Reference systems",
        "",
        "Inference only, with the same metric settings. These systems are pretrained on far more",
        "data than this study uses and are shown for orientation, not as competitors. Licenses are",
        "as declared on the model pages.",
        "",
        *_table([*header, "Test chrF++"], rows),
    ]


def _length_section(result: dict[str, Any]) -> list[str]:
    systems = result["length_buckets"]
    counts = [str(row["sentences"]) for row in systems[0]["buckets"]]
    labels = [row["bucket"] for row in systems[0]["buckets"]]
    lines = [
        "## Scores by source length",
        "",
        "Test set, grouped by the number of whitespace words of the Turkish source. Each group is",
        "scored as its own corpus; the first system is the teacher.",
    ]
    for metric, title in (("chrf", "chrF++"), ("bleu", "BLEU")):
        rows = [
            [
                system["system"],
                *("-" if r[metric] is None else f"{r[metric]:.2f}" for r in system["buckets"]),
            ]
            for system in systems
        ]
        rows.insert(0, ["sentences", *counts])
        lines += ["", f"{title}:", "", *_table(["System", *labels], rows)]
    return lines
