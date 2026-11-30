"""Start and stop one serving mode with Docker Compose."""

import os
import subprocess
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path

from loadtest.targets import MODES, Mode

COMPOSE_FILE = Path(__file__).parents[1] / "compose.yaml"


def compose_command(service: str, *args: str) -> list[str]:
    return ["docker", "compose", "-f", str(COMPOSE_FILE), "--profile", service, *args]


def mode_environment(
    mode: Mode, model: str, bundles: Path | None, base: Mapping[str, str]
) -> dict[str, str]:
    """``base`` without serving settings of the caller, plus those of this mode."""
    environment = {key: value for key, value in base.items() if not key.startswith("NMT_")}
    environment |= mode.environment | {"NMT_MODEL": model}
    if bundles is not None:
        environment["NMT_BUNDLES"] = str(bundles.resolve())
    return environment


@contextmanager
def running(mode: str, model: str, log: Path, bundles: Path | None = None) -> Iterator[str]:
    """Yield the base URL of a freshly started, healthy server; its log goes to ``log``."""
    settings = MODES[mode]
    environment = mode_environment(settings, model, bundles, os.environ)
    service = settings.service

    def compose(*args: str, **options: object) -> None:
        subprocess.run(compose_command(service, *args), env=environment, check=True, **options)

    log.parent.mkdir(parents=True, exist_ok=True)
    try:
        with log.open("w", encoding="utf-8") as output:
            compose(
                "up",
                "--detach",
                "--force-recreate",
                "--wait",
                "--wait-timeout",
                "300",
                service,
                stdout=output,
                stderr=subprocess.STDOUT,
            )
        yield f"http://127.0.0.1:{settings.port}"
    finally:
        with log.open("a", encoding="utf-8") as output:
            compose("logs", "--no-color", service, stdout=output, stderr=subprocess.STDOUT)
            compose("down", stdout=output, stderr=subprocess.STDOUT)


def image_id(service: str) -> str:
    """The identifier of the image a service runs."""
    name = f"tr-en-nmt/{service}:local"
    command = ["docker", "image", "inspect", "--format", "{{.Id}}", name]
    return subprocess.run(command, check=True, capture_output=True, text=True).stdout.strip()
