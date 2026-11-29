"""Train a small model on the synthetic task and require near-perfect translations.

Run from the repository root. Every launch writes into a new directory.
"""

import argparse
import os
import sys
import time
from pathlib import Path

from nmt.config import load_config
from nmt.decode import DecodeConfig
from nmt.evaluate import EvaluateConfig, evaluate
from nmt.tokenizer import TokenizerConfig, train_tokenizer
from nmt.toy import ToyConfig, write_toy_task
from nmt.train import TrainConfig, train


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="default: a new directory under runs/")
    parser.add_argument("--min-bleu", type=float, default=95.0)
    args = parser.parse_args()
    started = time.monotonic()
    out = args.out or Path(f"runs/smoke-{time.strftime('%Y%m%d-%H%M%S')}-{os.getpid()}")
    data = out / "data"

    toy = load_config(ToyConfig, Path("configs/toy.yaml"), [f"out_dir={data}"])
    write_toy_task(toy)
    tokenizer = train_tokenizer(
        TokenizerConfig(vocab_size=200, num_threads=4),
        [data / "train.tr", data / "train.en"],
        data,
    )
    paths = {
        "run_dir": out / "run",
        "tokenizer": tokenizer,
        "train_source": data / "train.tr",
        "train_target": data / "train.en",
        "valid_source": data / "valid.tr",
        "valid_target": data / "valid.en",
        "cache_dir": data / "cache",
    }
    overrides = [f"{key}={value}" for key, value in paths.items()]
    # More threads than cores slows small CPU models down considerably.
    overrides.append(f"threads={min(4, len(os.sched_getaffinity(0)))}")
    config = load_config(TrainConfig, Path("configs/toy_train.yaml"), overrides)
    train(config)

    result = evaluate(
        EvaluateConfig(
            checkpoint=str(out / "run" / "checkpoints" / "best.pt"),
            tokenizer=str(tokenizer),
            source=str(data / "test.tr"),
            reference=str(data / "test.en"),
            output_prefix=str(out / "test"),
            decode=DecodeConfig(beam_size=4, max_length=config.validation.max_length),
            device="cpu",
        )
    )
    bleu = result["metrics"]["bleu"]["score"]
    passed = bleu >= args.min_bleu
    print(
        f"smoke {'passed' if passed else 'FAILED'}: test BLEU {bleu:.2f} "
        f"(required {args.min_bleu}) in {time.monotonic() - started:.0f}s, output in {out}"
    )
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
