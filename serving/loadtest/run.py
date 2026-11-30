"""Load test every serving mode. Run from the repository root with ``PYTHONPATH=serving``.

Each combination of model, mode and repeat starts a fresh server and is saved to its own file;
files that exist are kept, so an interrupted run continues where it stopped.
"""

import argparse
import urllib.request
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from loadtest.measure import run_locust, summarize
from loadtest.stack import image_id, running
from loadtest.targets import MODES, batch_counters
from nmt.files import sha256_file, write_json
from nmt.gpu_monitor import GpuMonitor
from nmt.provenance import git_commit
from nmt.serving import read_info


def mode_order(modes: Sequence[str], repeat: int) -> list[str]:
    """The modes rotated by one place per repeat, so that none always runs first."""
    shift = (repeat - 1) % len(modes)
    return [*modes[shift:], *modes[:shift]]


def metrics_page(port: int) -> str:
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=30) as response:
        return response.read().decode("utf-8")


def measure_server(args: argparse.Namespace, model: str, mode: str, repeat: int) -> dict[str, Any]:
    settings = MODES[mode]
    name = f"{model}--{mode}--r{repeat}"
    work = args.work / name
    # Created before the server starts, so that its memory is counted.
    monitor = GpuMonitor()
    rows = []
    try:
        with running(mode, model, work / "server.log", args.bundles) as url:
            image = image_id(settings.service)
            for users in args.concurrency:
                before = batch_counters(settings.service, metrics_page(settings.metrics_port))
                monitor.reset()
                records, busy = run_locust(
                    mode,
                    users,
                    args.warmup + args.duration,
                    url,
                    args.sentences,
                    work / f"records-{users}.json",
                    work / f"locust-{users}.log",
                    seed=repeat,
                )
                gpu = monitor.summary()
                after = batch_counters(settings.service, metrics_page(settings.metrics_port))
                batches = after[1] - before[1]
                row = {
                    "concurrency": users,
                    **summarize(records, args.warmup, args.duration),
                    "mean_batch_sentences": (after[0] - before[0]) / batches if batches else None,
                    "gpu": gpu,
                    "load_generator_cpu_warning": busy,
                }
                rows.append(row)
                print(
                    f"{name} c={users}: {row['rps']:.1f} req/s, p50 {row['p50_ms']} ms, "
                    f"failures {row['failures']}",
                    flush=True,
                )
        device = monitor.device()
    finally:
        monitor.close()
    info = read_info(args.bundles / model)
    return {
        "model": model,
        "served_model": info.model,
        "compute_type": info.compute_type,
        "mode": mode,
        "repeat": repeat,
        "image_id": image,
        "device": device,
        "warmup_seconds": args.warmup,
        "measured_seconds": args.duration,
        "sentences": str(args.sentences),
        "sentences_sha256": sha256_file(args.sentences),
        "rows": rows,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=["student", "teacher"])
    parser.add_argument("--modes", nargs="+", default=list(MODES), choices=list(MODES))
    parser.add_argument("--concurrency", nargs="+", type=int, default=[1, 4, 16, 64])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--duration", type=int, default=60)
    parser.add_argument("--sentences", type=Path, default=Path("data/wmt16_tr_en/valid.tr"))
    parser.add_argument("--bundles", type=Path, default=Path("runs/serving"))
    parser.add_argument("--work", type=Path, default=Path("runs/loadtest"))
    parser.add_argument("--out", type=Path, default=Path("results/m8/load"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    for repeat in range(1, args.repeats + 1):
        for model in args.models:
            for mode in mode_order(args.modes, repeat):
                path = args.out / f"{model}--{mode}--r{repeat}.json"
                if path.exists():
                    print(f"{path}: already measured", flush=True)
                    continue
                commit = git_commit()
                result = measure_server(args, model, mode, repeat)
                write_json(path, {"git_commit": commit, **result})


if __name__ == "__main__":
    main()
