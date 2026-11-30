"""Run Locust at one concurrency and summarize the requests of the measured window."""

import json
import os
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

LOCUSTFILE = Path(__file__).with_name("locustfile.py")


def summarize(records: Sequence[Sequence[Any]], warmup: float, duration: float) -> dict[str, Any]:
    """Describe the requests that completed after the warm-up and within the measured time."""
    window = [r for r in records if warmup <= r[0] < warmup + duration]
    latencies = [latency for _, latency, ok in window if ok]
    failures = len(window) - len(latencies)
    percentiles = np.percentile(latencies, (50, 95, 99)) if latencies else (None,) * 3
    return {
        "requests": len(window),
        "failures": failures,
        "error_rate": failures / len(window) if window else None,
        # Successful requests per second.
        "rps": len(latencies) / duration,
        **{
            f"p{p}_ms": None if value is None else float(value)
            for p, value in zip((50, 95, 99), percentiles, strict=True)
        },
    }


def locust_command(users: int, seconds: int, host: str) -> list[str]:
    return [
        sys.executable,
        "-m",
        "locust",
        "--locustfile",
        str(LOCUSTFILE),
        "--headless",
        "--users",
        str(users),
        # All users start in the first second, which belongs to the warm-up.
        "--spawn-rate",
        str(users),
        "--run-time",
        f"{seconds}s",
        "--stop-timeout",
        "60",
        "--only-summary",
        "--host",
        host,
    ]


def run_locust(
    mode: str,
    users: int,
    seconds: int,
    host: str,
    sentences: Path,
    records: Path,
    log: Path,
    seed: int,
) -> tuple[list, bool]:
    """Return the request records and whether Locust warned that the load generator was busy."""
    records.parent.mkdir(parents=True, exist_ok=True)
    records.unlink(missing_ok=True)
    environment = os.environ | {
        "NMT_MODE": mode,
        "NMT_SENTENCES": str(sentences.resolve()),
        "NMT_RECORDS": str(records.resolve()),
        "NMT_SEED": str(seed),
        # Makes the loadtest package importable in the Locust process.
        "PYTHONPATH": str(LOCUSTFILE.parents[1]),
    }
    with log.open("w", encoding="utf-8") as output:
        # Locust exits with 1 when any request failed; the records show that.
        process = subprocess.run(
            locust_command(users, seconds, host),
            env=environment,
            stdout=output,
            stderr=subprocess.STDOUT,
            timeout=seconds + 300,
            check=False,
        )
    if process.returncode not in (0, 1) or not records.exists():
        raise RuntimeError(f"locust failed with status {process.returncode}; see {log}")
    busy = "CPU usage above" in log.read_text(encoding="utf-8")
    return json.loads(records.read_text(encoding="utf-8")), busy
