"""Train on the first pairs of the training data until the model reproduces them.

Run from the repository root. The same pairs serve as validation data.
"""

import argparse
import json
import sys
import time
from pathlib import Path

from nmt.config import load_config
from nmt.files import read_lines, write_json, write_lines
from nmt.provenance import git_commit
from nmt.train import TrainConfig, train


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/overfit.yaml"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/wmt16_tr_en"))
    parser.add_argument("--pairs", type=int, default=200)
    parser.add_argument("--max-loss", type=float, default=0.01, help="nats per target token")
    parser.add_argument("--out", type=Path, help="default: a new directory under runs/")
    parser.add_argument("--result", type=Path, default=Path("results/m3_overfit.json"))
    args = parser.parse_args()
    commit = git_commit()
    out = args.out or Path(f"runs/overfit-{time.strftime('%Y%m%d-%H%M%S')}")
    subset = {language: out / "data" / f"subset.{language}" for language in ("tr", "en")}
    for language, path in subset.items():
        write_lines(path, read_lines(args.data_dir / f"train.{language}")[: args.pairs])
    paths = {
        "run_dir": out / "run",
        "train_source": subset["tr"],
        "train_target": subset["en"],
        "valid_source": subset["tr"],
        "valid_target": subset["en"],
        "cache_dir": out / "data" / "cache",
    }
    config = load_config(TrainConfig, args.config, [f"{k}={v}" for k, v in paths.items()])
    summary = train(config)

    metrics = (out / "run" / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
    final = [record for record in map(json.loads, metrics) if record["kind"] == "valid"][-1]
    passed = final["nll"] < args.max_loss
    run = json.loads((out / "run" / "run.json").read_text(encoding="utf-8"))
    write_json(
        args.result,
        {
            "git_commit": commit,
            "config": str(args.config),
            "pairs": args.pairs,
            "updates": final["update"],
            "parameters": run["parameters"],
            "device": run["sessions"][-1]["device"],
            "nll_per_token": final["nll"],
            "perplexity": final["ppl"],
            "greedy_bleu_on_the_same_pairs": final["bleu"],
            "max_loss": args.max_loss,
            "passed": passed,
            "summary": summary,
        },
    )
    print(
        f"overfit {'passed' if passed else 'FAILED'}: nll {final['nll']:.5f} per token "
        f"(required < {args.max_loss}), greedy BLEU {final['bleu']:.2f}, output in {out}"
    )
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
