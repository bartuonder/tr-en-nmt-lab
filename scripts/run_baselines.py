"""Score the pretrained reference systems. Run from the repository root.

uv run --group baselines python scripts/run_baselines.py
"""

import argparse
import os
from pathlib import Path

# Downloads stay inside the repository directory, and nothing is reported back.
os.environ.setdefault("HF_HOME", "data/huggingface")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("DISABLE_SAFETENSORS_CONVERSION", "1")

from nmt.baselines import REFERENCES, evaluate_reference, load_translator
from nmt.study_eval import EvaluationPlan


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", type=Path, default=Path("runs/references"))
    parser.add_argument("--results-dir", type=Path, default=Path("results/references"))
    parser.add_argument(
        "--only", nargs="+", choices=[r.name for r in REFERENCES], help="default: all"
    )
    args = parser.parse_args()
    for reference in REFERENCES:
        if args.only and reference.name not in args.only:
            continue
        result = evaluate_reference(
            reference,
            lambda reference=reference: load_translator(reference),
            EvaluationPlan(),
            args.runs_dir,
            args.results_dir,
        )
        for split in ("valid", "test"):
            metrics = result[split]["metrics"]
            print(
                f"{reference.name} {split}: BLEU {metrics['bleu']['score']:.2f}  "
                f"chrF++ {metrics['chrf']['score']:.2f}"
            )


if __name__ == "__main__":
    main()
