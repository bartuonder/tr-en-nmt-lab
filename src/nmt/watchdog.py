"""Run a job and start it again when it stops logging or exits with an error.

The job has to resume by itself, as training does from its last checkpoint.
"""

import contextlib
import json
import os
import signal
import subprocess
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


@dataclass
class WatchdogConfig:
    stall_minutes: float = 5.0
    max_restarts: int = 3
    poll_seconds: float = 10.0
    # Between asking a job to stop and killing it.
    grace_seconds: float = 30.0


def run_supervised(
    command: Sequence[str],
    *,
    console: Path,
    watched: Sequence[Path],
    restart_log: Path,
    config: WatchdogConfig,
    progress: Callable[[], int | None] = lambda: None,
) -> bool:
    """Return True once the job exits successfully, False when its restarts are used up.

    A job stalls when none of the ``watched`` files changes for ``stall_minutes``. Restarts are
    counted in ``restart_log``, so the limit also holds across supervisors.
    """
    while True:
        reason = _attempt(command, console, watched, config)
        if reason is None:
            return True
        used = sum(entry["action"] == "restart" for entry in read_restarts(restart_log))
        action = "restart" if used < config.max_restarts else "gave up"
        entry = {
            "time": datetime.now(UTC).isoformat(timespec="seconds"),
            "action": action,
            "restart": used + 1 if action == "restart" else used,
            "reason": reason,
            "last_logged_update": progress(),
        }
        restart_log.parent.mkdir(parents=True, exist_ok=True)
        with restart_log.open("a", encoding="utf-8") as handle:
            handle.write(f"{json.dumps(entry)}\n")
        print(f"{entry['time']}  {action}: {reason} ({restart_log})", flush=True)
        if action == "gave up":
            return False


def read_restarts(restart_log: Path) -> list[dict[str, Any]]:
    if not restart_log.exists():
        return []
    return [json.loads(line) for line in restart_log.read_text(encoding="utf-8").splitlines()]


def _attempt(
    command: Sequence[str], console: Path, watched: Sequence[Path], config: WatchdogConfig
) -> str | None:
    """Run the job once and return why it failed, or None if it succeeded."""
    console.parent.mkdir(parents=True, exist_ok=True)
    with console.open("a", encoding="utf-8") as output:
        # Its own process group, so that helpers it starts can be stopped with it.
        process = subprocess.Popen(
            command,
            stdin=subprocess.DEVNULL,
            stdout=output,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    try:
        seen, changed = _stamp(watched), time.monotonic()
        while True:
            try:
                status = process.wait(timeout=config.poll_seconds)
            except subprocess.TimeoutExpired:
                current = _stamp(watched)
                if current != seen:
                    seen, changed = current, time.monotonic()
                elif time.monotonic() - changed >= config.stall_minutes * 60:
                    silent = time.monotonic() - changed
                    return f"stalled: nothing logged for {silent:.0f} s"
                continue
            return None if status == 0 else f"exit status {status}"
    finally:
        if process.poll() is None:
            _stop(process, config.grace_seconds)


def _stamp(paths: Sequence[Path]) -> list[tuple[int, int] | None]:
    stamps = []
    for path in paths:
        try:
            status = path.stat()
        except FileNotFoundError:
            stamps.append(None)
        else:
            stamps.append((status.st_mtime_ns, status.st_size))
    return stamps


def _stop(process: subprocess.Popen, grace_seconds: float) -> None:
    os.killpg(process.pid, signal.SIGTERM)
    with contextlib.suppress(subprocess.TimeoutExpired):
        process.wait(timeout=grace_seconds)
    # Also reaches helpers that outlived the job, and a job that ignored the first signal.
    with contextlib.suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGKILL)
    process.wait()
