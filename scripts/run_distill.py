"""Build the distilled training set under the watchdog. Run from the repository root."""

import argparse
import signal
import sys
from pathlib import Path

from nmt.config import add_config_args, load_config
from nmt.distill import DistillConfig
from nmt.watchdog import WatchdogConfig, run_supervised


def interrupt(signum: int, frame: object) -> None:
    raise KeyboardInterrupt


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    add_config_args(parser)
    args = parser.parse_args()
    config = load_config(DistillConfig, args.config, args.overrides)
    signal.signal(signal.SIGTERM, interrupt)
    signal.signal(signal.SIGHUP, interrupt)
    command = [sys.executable, "-m", "nmt.distill"]
    if args.config:
        command += ["--config", str(args.config)]
    if args.overrides:
        command += ["--set", *args.overrides]
    console = Path(config.restart_log).parent / "console.log"
    finished = run_supervised(
        command,
        console=console,
        watched=[console],
        restart_log=Path(config.restart_log),
        config=WatchdogConfig(),
    )
    print(f"distillation {'finished' if finished else 'FAILED'}; log in {console}")
    return 0 if finished else 1


if __name__ == "__main__":
    sys.exit(main())
