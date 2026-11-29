"""Train and evaluate the runs of a study under a watchdog. Run from the repository root.

Launching the same study again continues it: finished runs are skipped.
"""

import argparse
import signal
import sys

from nmt.config import add_config_args
from nmt.study import run_study


def interrupt(signum: int, frame: object) -> None:
    # So that closing the terminal also stops the job that runs in its own process group.
    raise KeyboardInterrupt


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    add_config_args(parser)
    args = parser.parse_args()
    if args.config is None:
        parser.error("--config is required")
    signal.signal(signal.SIGTERM, interrupt)
    signal.signal(signal.SIGHUP, interrupt)
    report = run_study(args.config, args.overrides)
    failed = [run for run in report["runs"] if run["status"] != "finished"]
    restarts = sum(run["restarts"] for run in report["runs"])
    print(
        f"study {report['study']}: {len(report['runs']) - len(failed)} of {len(report['runs'])} "
        f"runs finished, {restarts} restarts"
    )
    for run in failed:
        print(f"  failed: {run['name']} during {run['stage']} after {run['restarts']} restarts")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
