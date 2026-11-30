"""Compare COMET with chrF++ and BLEU on the stored test outputs (a post-hoc analysis)."""

import csv
import itertools
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from nmt.files import sha256_file
from nmt.stats import paired_bootstrap_means, spearman

METRICS = ("comet", "chrf", "bleu")


def load_scores(results: Path) -> tuple[dict[str, Any], dict[str, list[float]]]:
    """The scoring record and the segment scores of each system, verified against each other."""
    record = json.loads((results / "comet" / "scores.json").read_text(encoding="utf-8"))
    path = Path(record["segments"])
    if sha256_file(path) != record["segments_sha256"]:
        raise ValueError(f"{path} is not the file the scores were recorded with")
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.reader(handle))
    segments = {name: [float(row[i]) for row in rows[1:]] for i, name in enumerate(rows[0])}
    for entry in record["systems"]:
        values = segments[entry["system"]]
        # The file keeps six decimals.
        mean = sum(values) / len(values)
        if len(values) != entry["sentences"] or abs(mean - entry["score"]) > 1e-5:
            raise ValueError(f"{entry['system']}: segment scores do not give the recorded score")
    return record, segments


def system_rows(record: dict[str, Any], results: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Every scored system with its three metrics; ``results`` are the systems' results files."""
    by_name = {result["name"]: result for result in results}
    rows = []
    for entry in record["systems"]:
        test = by_name[entry["system"]]["test"]
        if test["hypotheses_sha256"] != entry["hypotheses_sha256"]:
            raise ValueError(f"{entry['system']}: COMET scored another output")
        rows.append(
            {
                "system": entry["system"],
                "comet": entry["score"],
                "chrf": test["metrics"]["chrf"]["score"],
                "bleu": test["metrics"]["bleu"]["score"],
            }
        )
    for metric in METRICS:
        ordered = sorted(rows, key=lambda row: row[metric], reverse=True)
        for rank, row in enumerate(ordered, start=1):
            row[f"{metric}_rank"] = rank
    return rows


def disagreements(rows: Sequence[dict[str, Any]], first: str, second: str) -> list[list[str]]:
    """Pairs of systems that the two metrics order differently."""
    return [
        [a["system"], b["system"]]
        for a, b in itertools.combinations(rows, 2)
        if (a[first] - b[first]) * (a[second] - b[second]) < 0
    ]


def agreement(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """How far each pair of metrics orders the systems alike."""
    return [
        {
            "first": first,
            "second": second,
            "systems": len(rows),
            "spearman": spearman([r[first] for r in rows], [r[second] for r in rows]),
            "pairs": len(rows) * (len(rows) - 1) // 2,
            "ordered_differently": disagreements(rows, first, second),
        }
        for first, second in itertools.combinations(METRICS, 2)
    ]


def distillation_effects(
    effects: Sequence[dict[str, Any]],
    students: Sequence[dict[str, Any]],
    segments: dict[str, list[float]],
) -> list[dict[str, Any]]:
    """Each distilled-against-real comparison with its COMET difference added.

    ``effects`` are the comparisons of the distillation summary and ``students`` its systems.
    """
    found = []
    for effect in effects:
        layers, d_model = effect["student"].split("-d")
        pair = {
            row["data"]: row["system"]
            for row in students
            if (row["layers"], row["d_model"]) == (layers.replace("x", "+"), int(d_model))
        }
        real, distilled = segments[pair["real"]], segments[pair["distilled"]]
        found.append(
            {
                "student": effect["student"],
                "comet_delta": sum(distilled) / len(distilled) - sum(real) / len(real),
                "comet_p": paired_bootstrap_means(real, distilled),
                **{key: effect[key] for key in ("chrf_delta", "chrf_p", "bleu_delta", "bleu_p")},
            }
        )
    return found


def analyse(results: Path) -> dict[str, Any]:
    record, segments = load_scores(results)
    summary = json.loads((results / "m6" / "summary.json").read_text(encoding="utf-8"))
    names = [entry["system"] for entry in record["systems"]]
    files = [*(results / "runs").glob("*.json"), *(results / "students").glob("*.json")]
    files += (results / "references").glob("*.json")
    contents = [json.loads(path.read_text(encoding="utf-8")) for path in files]
    rows = system_rows(record, [c for c in contents if c["name"] in names])
    own = [row for row in rows if row["system"] in {s["system"] for s in summary["systems"]}]
    return {
        "post_hoc": True,
        "systems": rows,
        "agreement": agreement(rows),
        "agreement_own_models": agreement(own),
        "distilled_against_real": distillation_effects(
            summary["distilled_against_real"], summary["systems"], segments
        ),
    }
