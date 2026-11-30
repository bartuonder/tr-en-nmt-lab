"""Bundle the model of a finished smoke run, to try the servers without the translation data.

The result translates the synthetic words of the smoke task only. Run from the repository root.
"""

import argparse
from pathlib import Path

from nmt.decode import DecodeConfig
from nmt.serving_bundle import bundle_from_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="output directory of smoke.py")
    parser.add_argument("--out", type=Path, default=Path("runs/serving-demo"))
    args = parser.parse_args()
    target = bundle_from_checkpoint(
        args.run / "run" / "checkpoints" / "best.pt",
        args.run / "data" / "bpe_200.model",
        args.out / "student",
        compute_type="int8_float16",
        decode=DecodeConfig(beam_size=4, length_penalty=1.0, max_length=40),
        patience=2.0,
    )
    print(f"{target}: try it with sentences from {args.run / 'data' / 'test.tr'}")


if __name__ == "__main__":
    main()
