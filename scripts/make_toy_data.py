"""Write the synthetic parallel task used for fast end-to-end tests."""

import argparse

from nmt.config import add_config_args, load_config
from nmt.toy import ToyConfig, write_toy_task


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_config_args(parser)
    args = parser.parse_args()
    config = load_config(ToyConfig, args.config, args.overrides)
    write_toy_task(config)
    print(
        f"wrote {config.train_pairs}/{config.valid_pairs}/{config.test_pairs} "
        f"train/valid/test pairs to {config.out_dir} (seed {config.seed})"
    )


if __name__ == "__main__":
    main()
