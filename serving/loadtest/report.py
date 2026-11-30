"""Summarize the load test and identity check into ``docs/serving.md``. Run from the repository
root with ``PYTHONPATH=serving``.
"""

import argparse
import csv
import itertools
import json
from collections.abc import Sequence
from pathlib import Path
from statistics import median
from typing import Any

from loadtest.targets import MODES
from nmt.files import atomic_path
from nmt.provenance import git_commit

MODE_NAMES = {
    "fastapi-none": "FastAPI, no batching",
    "fastapi-micro": "FastAPI, micro-batching",
    "triton": "Triton, dynamic batching",
}
# Measure: column title, decimals, whether more is better.
MEASURES = {
    "rps": ("Requests/s", 1, True),
    "p50_ms": ("p50 (ms)", 0, False),
    "p95_ms": ("p95 (ms)", 0, False),
    "p99_ms": ("p99 (ms)", 0, False),
    "error_rate": ("Error rate", 4, False),
    "gpu_gib": ("GPU memory (GiB)", 2, False),
    "mean_batch_sentences": ("Sentences per batch", 1, None),
}
# The measures by which modes and models are compared.
RANKED = ("rps", "p50_ms", "p99_ms")

Key = tuple[str, str, int]


def summarize_repeats(results: Sequence[dict[str, Any]], repeats: int) -> dict[Key, dict]:
    """Median and range over the repeats of every model, mode and concurrency."""
    values: dict[Key, dict[str, list[float]]] = {}
    for result in results:
        for row in result["rows"]:
            key = (result["model"], result["mode"], row["concurrency"])
            flat = row | {"gpu_gib": row["gpu"] and row["gpu"]["peak_vram_gib"]}
            measured = values.setdefault(key, {name: [] for name in MEASURES})
            for name in MEASURES:
                if flat[name] is not None:
                    measured[name].append(flat[name])
            measured.setdefault("seen", []).append(result["repeat"])
    summary = {}
    for key, measured in values.items():
        seen = measured.pop("seen")
        if sorted(seen) != list(range(1, repeats + 1)):
            raise ValueError(f"{key}: repeats {sorted(seen)}, expected {repeats}")
        summary[key] = {
            name: {"median": median(v), "low": min(v), "high": max(v)} if v else None
            for name, v in measured.items()
        }
    return summary


def separated(a: dict[str, float], b: dict[str, float]) -> bool:
    """Whether two medians differ by more than the larger of the two ranges."""
    spread = max(a["high"] - a["low"], b["high"] - b["low"])
    return abs(a["median"] - b["median"]) > spread


def compare_pair(summary: dict[Key, dict], first: Key, second: Key, measure: str) -> int:
    """1 if the first is better, -1 if the second is, 0 if they are not separated."""
    a, b = summary[first][measure], summary[second][measure]
    if a is None or b is None or not separated(a, b):
        return 0
    higher_is_better = MEASURES[measure][2]
    return 1 if (a["median"] > b["median"]) == higher_is_better else -1


def comparisons(summary: dict[Key, dict]) -> list[dict[str, Any]]:
    """Every pair of modes of a model, and teacher against student in every mode."""
    models = list(dict.fromkeys(key[0] for key in summary))
    modes = [mode for mode in MODES if any(key[1] == mode for key in summary)]
    levels = sorted({key[2] for key in summary})
    pairs = [
        ((model, a, users), (model, b, users))
        for model, users in itertools.product(models, levels)
        for a, b in itertools.combinations(modes, 2)
    ]
    pairs += [
        ((a, mode, users), (b, mode, users))
        for a, b in itertools.combinations(models, 2)
        for mode, users in itertools.product(modes, levels)
    ]
    found = []
    for first, second in pairs:
        if first not in summary or second not in summary:
            continue
        for measure in RANKED:
            sign = compare_pair(summary, first, second, measure)
            better = None if sign == 0 else (first if sign > 0 else second)
            found.append({"a": first, "b": second, "measure": measure, "better": better})
    return found


def write_csv(path: Path, summary: dict[Key, dict]) -> None:
    header = ["model", "mode", "concurrency"]
    header += [f"{name}_{part}" for name in MEASURES for part in ("median", "low", "high")]
    with (
        atomic_path(path) as temporary,
        temporary.open("w", encoding="utf-8", newline="") as handle,
    ):
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(header)
        for key, values in summary.items():
            cells = [
                values[name][part] if values[name] else None
                for name in MEASURES
                for part in ("median", "low", "high")
            ]
            writer.writerow([*key, *cells])


def markdown(
    summary: dict[Key, dict], results: Sequence[dict[str, Any]], identity: dict[str, Any]
) -> str:
    sections = [
        _header(results),
        _identity_section(identity),
        _load_section(summary, results),
        _comparison_section(summary),
        _limits(results),
    ]
    return "\n\n".join("\n".join(section) for section in sections) + "\n"


def _table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    lines = [f"| {' | '.join(header)} |", "|---" * len(header) + "|"]
    return lines + [f"| {' | '.join(row)} |" for row in rows]


def _cell(value: dict[str, float] | None, digits: int) -> str:
    if value is None:
        return "-"
    return f"{value['median']:.{digits}f} ({value['low']:.{digits}f} to {value['high']:.{digits}f})"


def _header(results: Sequence[dict[str, Any]]) -> list[str]:
    first = results[0]
    device = first["device"] or {}
    served = {r["model"]: f"`{r['served_model']}` ({r['compute_type']})" for r in results}
    repeats = max(r["repeat"] for r in results)
    return [
        "# Serving and load test",
        "",
        "Written by `serving/loadtest/report.py` from the files in `results/m8/`. Modes,",
        "settings and how differences are read were fixed beforehand in",
        "`research_questions.md`. Setup instructions are in `serving/README.md`.",
        "",
        f"- Hardware: {device.get('name', 'unknown')}, driver {device.get('driver', 'unknown')};",
        "  servers in Docker containers under WSL2, load generator on the same machine.",
        "- Models: " + "; ".join(f"{name} = {value}" for name, value in served.items()) + ".",
        f"- Load: closed-loop clients, one validation sentence per request, "
        f"{first['warmup_seconds']} s warm-up excluded, {first['measured_seconds']} s measured,",
        f"  {repeats} repeats, each with a freshly started server; the order of the modes",
        "  rotates between repeats.",
        "- Both batching modes combine at most 32 sentences and wait at most 5 ms.",
    ]


def _identity_section(identity: dict[str, Any]) -> list[str]:
    total = identity["sentences"]
    rows = [
        [
            check["model"],
            check["compute_type"],
            MODE_NAMES[entry["mode"]],
            *(
                f"{entry[scenario]['identical']}/{total}"
                for scenario in ("one_by_one", "fixed_requests", "concurrent")
            ),
        ]
        for check in identity["checks"]
        for entry in check["modes"]
    ]
    verdict = (
        "**Every mode gave the offline output wherever it translated the same batches.**"
        if identity["required_passed"]
        else "**The required identity check failed.**"
    )
    lines = [
        "## Identical answers",
        "",
        f'{total} sampled validation sentences. "One by one" and "fixed requests" of '
        f"{identity['request_size']}",
        "sentences give every mode the same batches and are compared with an offline translation",
        f'of those batches. "Concurrent" sends {identity["clients"]} requests at a time, so that',
        "batches depend on timing; it is compared with the one-by-one output.",
        "",
        *_table(
            ["Model", "Compute type", "Mode", "One by one", "Fixed requests", "Concurrent"], rows
        ),
        "",
        verdict,
    ]
    varying = [row for row in rows if row[1] != "float32" and row[5] != f"{total}/{total}"]
    if varying:
        lines += [
            "",
            "With `int8_float16` the output of a sentence depends on which sentences share its",
            "batch, so servers that batch concurrent requests do not always repeat the",
            "one-by-one translation. Serve `float32` where identical output matters more than",
            "memory and throughput.",
        ]
    return lines


def _load_section(summary: dict[Key, dict], results: Sequence[dict[str, Any]]) -> list[str]:
    header = ["Mode", "Clients", *(title for title, _, _ in MEASURES.values())]
    lines = [
        "## Load test",
        "",
        "Median over the repeats, with the lowest and highest repeat. GPU memory is the highest",
        "device memory sampled during a measurement above the amount in use before the server",
        "started.",
    ]
    for model in dict.fromkeys(key[0] for key in summary):
        rows = [
            [
                MODE_NAMES[mode],
                str(users),
                *(_cell(values[name], digits) for name, (_, digits, _) in MEASURES.items()),
            ]
            for (name_, mode, users), values in sorted(
                summary.items(), key=lambda item: (item[0][2], list(MODES).index(item[0][1]))
            )
            if name_ == model
        ]
        lines += ["", f"### {model.capitalize()}", "", *_table(header, rows)]
    failures = sum(row["failures"] for result in results for row in result["rows"])
    requests = sum(row["requests"] for result in results for row in result["rows"])
    busy = sum(row["load_generator_cpu_warning"] for result in results for row in result["rows"])
    lines += [
        "",
        f"Failed requests in all measured windows: {failures} of {requests}. Measurements in",
        f"which the load generator reported high CPU use: {busy}.",
    ]
    return lines


def _comparison_section(summary: dict[Key, dict]) -> list[str]:
    """Tables of what is ahead, where the repeats separate two entries."""
    short = {"fastapi-none": "none", "fastapi-micro": "micro", "triton": "triton"}
    between_modes: dict[tuple, list[str]] = {}
    between_models: dict[tuple, list[str]] = {}
    for found in comparisons(summary):
        first, second, better = found["a"], found["b"], found["better"]
        if first[0] == second[0]:
            cells = between_modes.setdefault((first[0], first[2], found["measure"]), [])
            if better is not None:
                worse = second if better == first else first
                cells.append(f"{short[better[1]]} > {short[worse[1]]}")
        else:
            pair = f"{first[0]} vs {second[0]}"
            cells = between_models.setdefault((pair, first[1], first[2], found["measure"]), [])
            cells.append("-" if better is None else better[0])

    titles = [MEASURES[measure][0] for measure in RANKED]
    lines = [
        "## Which differences the repeats separate",
        "",
        "Two entries are ranked on a measure only if their medians differ by more than the",
        'larger of their ranges over the repeats; "-" means that no pair is separated. This is',
        'a rule of reading, not a significance test. "a > b" reads "a is better than b", for',
        "latencies as well.",
        "",
        "Between the modes of a model:",
        "",
    ]
    rows = []
    for model, users in dict.fromkeys((key[0], key[1]) for key in between_modes):
        cells = [", ".join(between_modes[model, users, m]) or "-" for m in RANKED]
        rows.append([model, str(users), *cells])
    lines += _table(["Model", "Clients", *titles], rows)
    if between_models:
        rows = []
        for pair, mode, users in dict.fromkeys(key[:3] for key in between_models):
            cells = [between_models[pair, mode, users, m][0] for m in RANKED]
            rows.append([pair, short[mode], str(users), *cells])
        lines += ["", "Between the models in the same mode (the better one is named):", ""]
        lines += _table(["Models", "Mode", "Clients", *titles], rows)
    return lines


def _limits(results: Sequence[dict[str, Any]]) -> list[str]:
    return [
        "## Limits",
        "",
        "- One GPU and one server instance; the load generator competes with the server for the",
        "  CPU of the same machine, and requests cross the Docker Desktop network layer.",
        "- The GPU clock was not fixed, and the machine also drives a desktop.",
        "- Closed-loop clients wait for each answer, so a slow server receives fewer requests;",
        "  the latencies do not describe a fixed arrival rate.",
        "- One batching setting per server and one translator instance; neither server was tuned.",
        "- Requests hold one sentence. Longer requests would batch differently.",
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--load", type=Path, default=Path("results/m8/load"))
    parser.add_argument("--identity", type=Path, default=Path("results/m8/identity.json"))
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--csv", type=Path, default=Path("results/m8/load.csv"))
    parser.add_argument("--markdown", type=Path, default=Path("docs/serving.md"))
    args = parser.parse_args()
    commit = git_commit()
    results = [json.loads(p.read_text("utf-8")) for p in sorted(args.load.glob("*.json"))]
    if not results:
        raise SystemExit(f"no load test results in {args.load}")
    identity = json.loads(args.identity.read_text(encoding="utf-8"))
    # Students first, as the default model.
    results.sort(key=lambda r: (r["model"], r["repeat"], list(MODES).index(r["mode"])))
    summary = summarize_repeats(results, args.repeats)
    write_csv(args.csv, summary)
    with atomic_path(args.markdown) as temporary:
        temporary.write_text(markdown(summary, results, identity), encoding="utf-8")
    print(f"{len(results)} server runs from {commit[:7]} -> {args.markdown}, {args.csv}")


if __name__ == "__main__":
    main()
