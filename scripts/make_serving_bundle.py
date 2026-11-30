"""Build the bundles the servers load, from exported models. Run from the repository root."""

import argparse
from pathlib import Path

from nmt.config import add_config_args, load_config
from nmt.serving import read_info
from nmt.serving_bundle import ServingConfig, build_bundle


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_config_args(parser)
    parser.add_argument("--models", nargs="+", default=["student", "teacher"])
    args = parser.parse_args()
    config = load_config(ServingConfig, args.config or Path("configs/serving.yaml"), args.overrides)
    for name in args.models:
        directory = build_bundle(config, name)
        info = read_info(directory)
        print(f"{directory}: {info.model}, {info.compute_type}, beam {info.beam_size}")


if __name__ == "__main__":
    main()
