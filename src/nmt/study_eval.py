"""Evaluate one run of a study: choose the length penalty on validation data, then score.

The test set never takes part in a choice. It is translated once per checkpoint of a run, and
again only if an extended grid changes the chosen penalty; the earlier result is then kept.
"""

import argparse
import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import torch
import yaml
from sacrebleu.metrics import BLEU
from sacremoses import MosesTokenizer

from nmt.checkpoint import load_model
from nmt.config import add_config_args, load_config
from nmt.decode import DecodeConfig
from nmt.evaluate import score, translate
from nmt.files import read_lines, sha256_file, write_json, write_lines
from nmt.model import Transformer, count_parameters
from nmt.provenance import git_commit
from nmt.report import latest_records, read_records, summarize_run
from nmt.runtime import Device, prefer_expandable_segments, resolve_device
from nmt.tokenizer import Tokenizer, tokenization_stats
from nmt.watchdog import read_restarts

CURVE_SPACING = 500
# The grid first used, and the values added after most runs chose its upper end.
FIRST_GRID = [0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0]
GRID_EXTENSION = [2.4, 2.8, 3.2, 3.6, 4.0, 5.0, 6.0]


@dataclass
class EvaluationPlan:
    valid_source: str = "data/wmt16_tr_en/valid.tr"
    valid_reference: str = "data/wmt16_tr_en/valid.en"
    test_source: str = "data/wmt16_tr_en/test.tr"
    test_reference: str = "data/wmt16_tr_en/test.en"
    test: bool = True
    select_by: Literal["chrf", "bleu"] = "chrf"
    length_penalties: list[float] = field(default_factory=lambda: FIRST_GRID + GRID_EXTENSION)
    beam_size: int = 5
    max_length: int = 256
    max_tokens: int = 4000
    # Also report BLEU on Moses-tokenized text, as many published results do.
    tokenized_bleu: bool = False
    device: Device = "auto"


def choose_length_penalty(grid: Sequence[dict[str, float]], metric: str) -> float:
    """Return the penalty with the highest ``metric``; ties go to the smaller penalty."""
    return max(grid, key=lambda row: (row[metric], -row["length_penalty"]))["length_penalty"]


def tokenized_bleu(hypotheses: Sequence[str], references: Sequence[str]) -> dict[str, Any]:
    """BLEU on Moses-tokenized English: an approximation of scores on tokenized text."""
    tokenizer = MosesTokenizer(lang="en")
    sides = [
        [tokenizer.tokenize(line, return_str=True, escape=False) for line in lines]
        for lines in (hypotheses, references)
    ]
    # force: the input is tokenized on purpose.
    metric = BLEU(tokenize="none", force=True)
    value = metric.corpus_score(sides[0], [sides[1]])
    return {"score": value.score, "signature": metric.get_signature().format()}


def evaluate_run(run_dir: Path, plan: EvaluationPlan, results_path: Path) -> dict[str, Any]:
    """Write the results file of a finished run, reusing what was measured for its checkpoint."""
    commit = git_commit()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    config = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
    best_path = run_dir / "checkpoints" / "best.pt"
    checksum = sha256_file(best_path)
    previous = None
    if results_path.exists():
        previous = json.loads(results_path.read_text(encoding="utf-8"))
        if previous["checkpoint"]["sha256"] != checksum:
            if previous["test"] is not None:
                raise ValueError(
                    f"{results_path} holds test set scores of another checkpoint; "
                    "the test set is translated only for a final model"
                )
            previous = None

    tokenizer = Tokenizer(Path(config["tokenizer"]))
    model, payload = load_model(best_path, resolve_device(plan.device))
    if payload["tokenizer_sha256"] != sha256_file(tokenizer.model_path):
        raise ValueError(f"{best_path} was trained with a different tokenizer")
    result = _describe(run_dir, config, tokenizer, model)
    result["checkpoint"] = {"path": str(best_path), "update": payload["update"], "sha256": checksum}
    result["decode"] = {
        "beam_size": plan.beam_size,
        "max_length": plan.max_length,
        "precision": "fp32",
    }
    if previous is None:
        result["selection"], outputs = select_length_penalty(plan, tokenizer, model, [])
        chosen = outputs[result["selection"]["length_penalty"]]
        result["valid"] = score_split(run_dir / "eval" / "valid.hyp", "valid", plan, chosen)
        result["evaluation_commit"] = commit
        result["test"] = None
    else:
        for key in ("selection", "valid", "test", "evaluation_commit", "decode", "original_grid"):
            if key in previous:
                result[key] = previous[key]
        _extend(run_dir, plan, tokenizer, model, result, commit)
    write_json(results_path, result)

    if plan.test and result["test"] is None:
        _translate_test(run_dir / "eval", plan, tokenizer, model, result, commit)
        write_json(results_path, result)
    if torch.cuda.is_available():
        peak = torch.cuda.max_memory_reserved() / 1024**3
        # The largest value over all launches that translated something for this checkpoint.
        result["evaluation_peak_vram_reserved_gib"] = max(
            peak, (previous or {}).get("evaluation_peak_vram_reserved_gib", 0.0)
        )
        write_json(results_path, result)
        print(f"peak VRAM reserved while evaluating: {peak:.2f} GiB", flush=True)
    return result


def select_length_penalty(
    plan: EvaluationPlan, tokenizer: Tokenizer, model: Transformer, known: list[dict[str, Any]]
) -> tuple[dict[str, Any], dict[float, list[str]]]:
    """Translate the validation set at every penalty without a ``known`` row, then choose."""
    sources = read_lines(Path(plan.valid_source))
    references = read_lines(Path(plan.valid_reference))
    measured = {row["length_penalty"] for row in known}
    grid, outputs = list(known), {}
    for penalty in [p for p in plan.length_penalties if p not in measured]:
        decode = DecodeConfig(plan.beam_size, penalty, plan.max_length)
        outputs[penalty] = translate(model, tokenizer, sources, decode, plan.max_tokens)
        metrics = score(outputs[penalty], references)
        detail = BLEU().corpus_score(outputs[penalty], [references])
        row = {
            "length_penalty": penalty,
            "bleu": metrics["bleu"]["score"],
            "chrf": metrics["chrf"]["score"],
            "brevity_penalty": detail.bp,
            "length_ratio": detail.sys_len / detail.ref_len,
        }
        grid.append(row)
        print(
            f"valid: length penalty {penalty}  BLEU {row['bleu']:.2f}  chrF++ {row['chrf']:.2f}  "
            f"length ratio {row['length_ratio']:.3f}",
            flush=True,
        )
    grid.sort(key=lambda row: row["length_penalty"])
    chosen = choose_length_penalty(grid, plan.select_by)
    ends = (grid[0]["length_penalty"], grid[-1]["length_penalty"])
    selection = {
        "metric": plan.select_by,
        "grid": grid,
        "length_penalty": chosen,
        "at_grid_edge": chosen in ends,
    }
    return selection, outputs


def _extend(
    run_dir: Path,
    plan: EvaluationPlan,
    tokenizer: Tokenizer,
    model: Transformer,
    result: dict[str, Any],
    commit: str,
) -> None:
    """Add penalties the stored selection lacks; replace the outputs only if the choice moves."""
    old = result["selection"]
    stored = {row["length_penalty"] for row in old["grid"]}
    if stored.issuperset(plan.length_penalties):
        return
    if plan.select_by != old["metric"]:
        raise ValueError(f"the stored selection used {old['metric']}, not {plan.select_by}")
    # The first selection is kept as it was; a later extension does not overwrite it.
    result.setdefault(
        "original_grid",
        {key: result[key] for key in ("selection", "valid", "test", "evaluation_commit")},
    )
    selection, outputs = select_length_penalty(plan, tokenizer, model, old["grid"])
    result["selection"] = selection
    result["evaluation_commit"] = commit
    chosen = selection["length_penalty"]
    if chosen == old["length_penalty"]:
        return
    # A new directory, so that the outputs behind the earlier scores remain.
    directory = run_dir / f"eval-penalty-{chosen}"
    result["valid"] = score_split(directory / "valid.hyp", "valid", plan, outputs[chosen])
    if result["test"] is not None:
        # The test scores must belong to the chosen penalty.
        _translate_test(directory, plan, tokenizer, model, result, commit)


def _translate_test(
    directory: Path,
    plan: EvaluationPlan,
    tokenizer: Tokenizer,
    model: Transformer,
    result: dict[str, Any],
    commit: str,
) -> None:
    penalty = result["selection"]["length_penalty"]
    print(f"test: translating with length penalty {penalty}", flush=True)
    stored = result["decode"]
    decode = DecodeConfig(stored["beam_size"], penalty, stored["max_length"])
    sources = read_lines(Path(plan.test_source))
    hypotheses = translate(model, tokenizer, sources, decode, plan.max_tokens)
    result["test"] = score_split(directory / "test.hyp", "test", plan, hypotheses)
    result["test"]["evaluation_commit"] = commit
    print(f"test: {_brief(result['test'])}", flush=True)


def score_split(
    output: Path, split: str, plan: EvaluationPlan, hypotheses: list[str]
) -> dict[str, Any]:
    """Write the output of one split to ``output`` and score it against the plan."""
    source = Path(getattr(plan, f"{split}_source"))
    reference = Path(getattr(plan, f"{split}_reference"))
    references = read_lines(reference)
    write_lines(output, hypotheses)
    detail = BLEU().corpus_score(hypotheses, [references])
    scored = {
        "source": str(source),
        "source_sha256": sha256_file(source),
        "reference": str(reference),
        "reference_sha256": sha256_file(reference),
        "sentences": len(hypotheses),
        "metrics": score(hypotheses, references),
        "brevity_penalty": detail.bp,
        "length_ratio": detail.sys_len / detail.ref_len,
        "hypotheses": str(output),
        "hypotheses_sha256": sha256_file(output),
    }
    if plan.tokenized_bleu:
        scored["tokenized_bleu"] = tokenized_bleu(hypotheses, references)
    return scored


def _describe(
    run_dir: Path, config: dict[str, Any], tokenizer: Tokenizer, model: Transformer
) -> dict[str, Any]:
    """Everything about a run that does not depend on translating."""
    summary = summarize_run(run_dir)
    if not summary["completed"]:
        raise ValueError(f"{run_dir} has not reached its last update")
    records = read_records(run_dir)
    train = latest_records(records, "train")
    # Over all records, so that earlier launches of a resumed run count too.
    peaks = {
        key: max((r[key] for r in records if key in r), default=None)
        for key in ("peak_vram_allocated_gib", "peak_vram_reserved_gib")
    }
    valid_source = read_lines(Path(config["valid_source"]))
    valid_target = read_lines(Path(config["valid_target"]))
    spacing = [r for r in train if r["update"] % CURVE_SPACING == 0] or train
    name = tokenizer.model_path.stem
    return {
        "name": run_dir.name,
        "tokenizer": config["tokenizer"],
        "tokenizer_name": name,
        "model_type": name.rsplit("_", 1)[0],
        "vocab_size": tokenizer.vocab_size,
        "tokenizer_sha256": sha256_file(tokenizer.model_path),
        "dropout": config["model"]["dropout"],
        "seed": config["seed"],
        "updates": summary["updates"],
        "epochs": summary["epochs"],
        "parameters": count_parameters(model),
        "fertility_source": tokenization_stats(tokenizer, valid_source)["fertility"],
        "fertility_target": tokenization_stats(tokenizer, valid_target)["fertility"],
        "training": {
            "train_seconds": summary["summary"]["train_seconds"],
            "updates_per_second": summary["updates_per_second"],
            "target_tokens_per_second": summary["target_tokens_per_second"],
            **peaks,
            "best_update": summary["summary"]["best_update"],
            "best_greedy_bleu": summary["summary"]["best_bleu"],
            "sessions": summary["sessions"],
            "restarts": read_restarts(run_dir / "restarts.jsonl"),
            "evaluation_restarts": read_restarts(run_dir / "eval_restarts.jsonl"),
            "config": config,
        },
        "curve": {"valid": latest_records(records, "valid"), "train": spacing},
    }


def _brief(scored: dict[str, Any]) -> str:
    metrics = scored["metrics"]
    return f"BLEU {metrics['bleu']['score']:.2f}  chrF++ {metrics['chrf']['score']:.2f}"


def main() -> None:
    from nmt.study import StudyConfig, plan_runs

    parser = argparse.ArgumentParser(description=__doc__)
    add_config_args(parser)
    parser.add_argument("--run", required=True, help="name of a run of the study")
    args = parser.parse_args()
    prefer_expandable_segments()
    study = load_config(StudyConfig, args.config, args.overrides)
    if args.run not in {run.name for run in plan_runs(study)}:
        raise SystemExit(f"{args.run} is not a run of study {study.name}: {asdict(study)}")
    result = evaluate_run(
        Path(study.runs_dir) / args.run,
        study.evaluation,
        Path(study.results_dir) / f"{args.run}.json",
    )
    print(f"valid: {_brief(result['valid'])}", flush=True)


if __name__ == "__main__":
    main()
