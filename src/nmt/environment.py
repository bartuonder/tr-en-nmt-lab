"""Describe the software and hardware that this repository runs on."""

import platform
import subprocess
from collections.abc import Sequence
from importlib import metadata
from pathlib import Path
from typing import Any

import ctranslate2
import torch

from nmt.files import sha256_file
from nmt.gpu_monitor import GpuMonitor


def installed_packages() -> dict[str, str]:
    """Name and version of every installed distribution, as pip freeze lists them."""
    found = {d.metadata["Name"].lower(): d.version for d in metadata.distributions()}
    return dict(sorted(found.items()))


def describe_environment(lockfile: Path = Path("uv.lock")) -> dict[str, Any]:
    monitor = GpuMonitor(enabled=torch.cuda.is_available())
    try:
        gpu = monitor.device()
    finally:
        monitor.close()
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "gpu": gpu,
        "cuda_of_torch": torch.version.cuda,
        "torch": torch.__version__,
        "ctranslate2": ctranslate2.__version__,
        "docker": _command_output(["docker", "version", "--format", "{{.Server.Version}}"]),
        "uv": _command_output(["uv", "--version"]),
        "uv_lock_sha256": sha256_file(lockfile),
        "packages": installed_packages(),
    }


def wandb_runs(results: Sequence[dict[str, Any]]) -> dict[str, list[str]]:
    """The Weights & Biases run ids of every training run, one per launch."""
    found = {}
    for result in results:
        sessions = result.get("training", {}).get("sessions", [])
        ids = [session["wandb_id"] for session in sessions if session.get("wandb_id")]
        if ids:
            found[result["name"]] = ids
    return dict(sorted(found.items()))


def _command_output(command: list[str]) -> str | None:
    try:
        done = subprocess.run(command, capture_output=True, text=True, timeout=60, check=True)
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout.strip()
