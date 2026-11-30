"""Measure every model on every engine, one process each, under the watchdog.

Finished variants are skipped, so an interrupted benchmark continues where it stopped.
"""

import argparse
import json
import signal
import sys
from pathlib import Path

from nmt.benchmark import variant_path
from nmt.benchmark_config import BenchmarkConfig, benchmark_models
from nmt.config import add_config_args, load_config
from nmt.watchdog import WatchdogConfig, run_supervised


def interrupt(signum: int, frame: object) -> None:
    raise KeyboardInterrupt


def is_measured(path: Path, checkpoint_sha256: str) -> bool:
    if not path.exists():
        return False
    return json.loads(path.read_text(encoding="utf-8"))["checkpoint_sha256"] == checkpoint_sha256


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    add_config_args(parser)
    args = parser.parse_args()
    config = load_config(BenchmarkConfig, args.config, args.overrides)
    signal.signal(signal.SIGTERM, interrupt)
    signal.signal(signal.SIGHUP, interrupt)
    models = benchmark_models(config)
    variants = [(model, engine) for model in models for engine in config.engines]
    failed = []
    for number, (model, engine) in enumerate(variants, start=1):
        label = f"{model['name']}--{engine}"
        path = variant_path(config, model["name"], engine)
        if is_measured(path, model["checkpoint"]["sha256"]):
            print(f"[{number}/{len(variants)}] {label}: already measured", flush=True)
            continue
        print(f"[{number}/{len(variants)}] {label}", flush=True)
        directory = Path(config.output_dir) / label
        command = [sys.executable, "-m", "nmt.benchmark", "--model", model["name"]]
        command += ["--engine", engine]
        if args.config:
            command += ["--config", str(args.config)]
        if args.overrides:
            command += ["--set", *args.overrides]
        console = directory / "console.log"
        finished = run_supervised(
            command,
            console=console,
            watched=[console],
            restart_log=directory / "restarts.jsonl",
            config=WatchdogConfig(),
        )
        if not finished:
            failed.append(label)
            print(f"  FAILED; log in {console}", flush=True)
    print(f"{len(variants) - len(failed)} of {len(variants)} variants measured", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
