"""Average the periodic checkpoints of a run, choosing how many on validation data.

Only the final checkpoint and the chosen average translate the test set.
"""

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml

from nmt.analysis import compare
from nmt.checkpoint import average_checkpoints, load_model, save_checkpoint
from nmt.decode import DecodeConfig
from nmt.evaluate import translate
from nmt.files import read_lines, sha256_file
from nmt.runtime import resolve_device
from nmt.study_eval import EvaluationPlan, score_split, select_length_penalty
from nmt.tokenizer import Tokenizer

FINAL = "final"


def snapshot_paths(run_dir: Path, count: int, last: int, spacing: int) -> list[Path]:
    """The ``count`` periodic checkpoints that end at update ``last``, oldest first."""
    if count < 1 or spacing < 1:
        raise ValueError("need a positive count and spacing")
    updates = range(last - spacing * (count - 1), last + 1, spacing)
    paths = [run_dir / "checkpoints" / f"update_{update:08d}.pt" for update in updates]
    missing = [path.name for path, update in zip(paths, updates, strict=True) if update < 1]
    missing += [path.name for path in paths if path.name not in missing and not path.is_file()]
    if missing:
        raise ValueError(f"{run_dir} lacks the checkpoints {', '.join(missing)}")
    return paths


def choose_count(scores: Mapping[int, float]) -> int:
    """The number of checkpoints with the highest score; ties go to the smaller number."""
    return min(scores, key=lambda count: (-scores[count], count))


def average_run(
    run_dir: Path, plan: EvaluationPlan, candidates: Sequence[int], work: Path
) -> dict[str, Any]:
    """Score the final checkpoint and each average on validation, then test two of them."""
    config = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
    updates, spacing = config["updates"], config["snapshot_every"]
    if not spacing:
        raise ValueError(f"{run_dir} was trained without periodic checkpoints")
    tokenizer = Tokenizer(Path(config["tokenizer"]))
    device = resolve_device(plan.device)
    checkpoints = {FINAL: snapshot_paths(run_dir, 1, updates, spacing)[0]}
    sources: dict[str, list[Path]] = {FINAL: [checkpoints[FINAL]]}
    for count in candidates:
        name = f"average-{count}"
        sources[name] = snapshot_paths(run_dir, count, updates, spacing)
        checkpoints[name] = work / f"{name}.pt"
        save_checkpoint(checkpoints[name], average_checkpoints(sources[name]))

    systems = {}
    for name, path in checkpoints.items():
        model, payload = load_model(path, device)
        if payload["tokenizer_sha256"] != sha256_file(tokenizer.model_path):
            raise ValueError(f"{path} was trained with a different tokenizer")
        print(f"{name}: choosing the length penalty", flush=True)
        selection, outputs = select_length_penalty(plan, tokenizer, model, [])
        chosen = outputs[selection["length_penalty"]]
        systems[name] = {
            "name": name,
            "checkpoint": {"path": str(path), "sha256": sha256_file(path)},
            "averaged": [
                {"file": source.name, "sha256": sha256_file(source)} for source in sources[name]
            ],
            "selection": selection,
            "valid": score_split(work / name / "valid.hyp", "valid", plan, chosen),
            "test": None,
        }

    count = choose_count(
        {c: systems[f"average-{c}"]["valid"]["metrics"]["chrf"]["score"] for c in candidates}
    )
    average = f"average-{count}"
    test_sources = read_lines(Path(plan.test_source))
    for name in (FINAL, average):
        model, _ = load_model(checkpoints[name], device)
        penalty = systems[name]["selection"]["length_penalty"]
        print(f"{name}: translating the test set with length penalty {penalty}", flush=True)
        decode = DecodeConfig(plan.beam_size, penalty, plan.max_length)
        outputs = translate(model, tokenizer, test_sources, decode, plan.max_tokens)
        systems[name]["test"] = score_split(work / name / "test.hyp", "test", plan, outputs)
    return {
        "run": run_dir.name,
        "updates": updates,
        "spacing": spacing,
        "candidates": list(candidates),
        "chosen_count": count,
        "systems": [systems[name] for name in checkpoints],
        "comparisons": {
            split: compare(systems[FINAL], systems[average], split) for split in ("valid", "test")
        },
    }
