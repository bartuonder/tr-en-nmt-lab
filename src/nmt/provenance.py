"""Record which code produced a result."""

import subprocess
from pathlib import Path


def git_commit(root: Path = Path(".")) -> str:
    """Return the HEAD hash, with ``-dirty`` appended if code differs from it.

    Changes under ``results/`` are ignored because they are outputs of runs.
    """
    try:
        head = _git(root, "rev-parse", "HEAD")
        changes = _git(root, "status", "--porcelain", "--", ".", ":(exclude)results")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return f"{head}-dirty" if changes else head


def _git(root: Path, *args: str) -> str:
    command = ["git", "-C", str(root), *args]
    return subprocess.run(command, check=True, capture_output=True, text=True).stdout.strip()
