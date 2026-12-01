"""Count the manual labels of a sample of translations, checked against the run they describe."""

import random
from collections.abc import Mapping
from typing import Any

SEVERITIES = ("major", "minor", "ok")
CATEGORIES = {
    "LEX": "wrong word or word sense",
    "ROLE": "wrong argument roles or clause structure",
    "OMIT": "source content missing",
    "HALL": "content that is not in the source",
    "MORPH": "tense, mood, negation, case, person or number",
    "FORM": "non-word, broken spelling or ungrammatical output",
    "NAME": "name, title, term or number rendered wrongly",
}


def sampled_lines(total: int, count: int, seed: int) -> list[int]:
    """The 1-based lines that ``sample_sentences`` draws from a split of ``total`` lines."""
    return sorted(index + 1 for index in random.Random(seed).sample(range(total), count))


def _check(entry: Mapping[str, Any]) -> None:
    line, severity, categories = entry["line"], entry["severity"], entry["categories"]
    if severity not in SEVERITIES:
        raise ValueError(f"line {line}: unknown severity {severity!r}")
    if unknown := set(categories) - set(CATEGORIES):
        raise ValueError(f"line {line}: unknown categories {sorted(unknown)}")
    if len(set(categories)) != len(categories):
        raise ValueError(f"line {line}: a category is listed twice")
    if (severity == "ok") == bool(categories):
        raise ValueError(f"line {line}: exactly the acceptable sentences have no category")


def summarise(labels: Mapping[str, Any], run: Mapping[str, Any]) -> dict[str, Any]:
    """Counts by severity and category; the labels must cover the sample of this run's outputs."""
    scored = run[labels["split"]]
    if labels["run"] != run["name"]:
        raise ValueError(f"the labels describe {labels['run']}, not {run['name']}")
    if labels["hypotheses_sha256"] != scored["hypotheses_sha256"]:
        raise ValueError("the labels describe other outputs than the run's")
    entries = labels["annotations"]
    for entry in entries:
        _check(entry)
    expected = sampled_lines(scored["sentences"], len(entries), labels["sampling_seed"])
    if [entry["line"] for entry in entries] != expected:
        raise ValueError("the labelled lines are not the sample drawn with this seed")
    categories = [
        {
            "category": name,
            "meaning": meaning,
            "sentences": sum(name in e["categories"] for e in entries),
            "major": sum(name in e["categories"] and e["severity"] == "major" for e in entries),
        }
        for name, meaning in CATEGORIES.items()
    ]
    return {
        "run": run["name"],
        "split": labels["split"],
        "sampling_seed": labels["sampling_seed"],
        "hypotheses_sha256": labels["hypotheses_sha256"],
        "sentences": len(entries),
        "severity": {s: sum(e["severity"] == s for e in entries) for s in SEVERITIES},
        "categories": sorted(categories, key=lambda row: -row["sentences"]),
    }
