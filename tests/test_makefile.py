import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
MAKEFILE = (ROOT / "Makefile").read_text()
PIPELINE = ["data", "tokenizers", "iwslt14", "ablation", "eval", "teacher", "distill"]
PIPELINE += ["export", "benchmark", "bundle", "serve", "loadtest", "report", "comet", "averaging"]
OTHERS = ["setup", "lint", "test", "smoke", "train", "serve-down", "environment"]


def dry_run(target: str) -> str:
    command = ["make", "--dry-run", "--no-print-directory", target]
    return subprocess.run(command, cwd=ROOT, check=True, capture_output=True, text=True).stdout


def targets() -> list[str]:
    return re.findall(r"^([a-z0-9-]+):", MAKEFILE, flags=re.MULTILINE)


def test_every_step_of_the_pipeline_has_a_target() -> None:
    assert set(PIPELINE + OTHERS) == set(targets())
    declared = re.findall(r"^\.PHONY: (.+)$", MAKEFILE, flags=re.MULTILINE)
    assert set(" ".join(declared).split()) == set(targets())


@pytest.mark.parametrize("target", PIPELINE + OTHERS)
def test_a_target_only_names_files_and_modules_that_exist(target: str) -> None:
    text = dry_run(target)

    assert text.strip()
    for path in re.findall(r"(?:scripts|configs|serving|metrics)/[\w/.-]+\.(?:py|yaml)", text):
        assert (ROOT / path).is_file(), path
    for module in re.findall(r"-m ((?:nmt|loadtest)\.\w+)", text):
        base = ROOT / ("src" if module.startswith("nmt") else "serving")
        assert (base / f"{module.replace('.', '/')}.py").is_file(), module


def test_the_serving_target_can_choose_the_server() -> None:
    command = ["make", "--dry-run", "serve", "SERVER=triton"]
    text = subprocess.run(command, cwd=ROOT, check=True, capture_output=True, text=True).stdout

    assert "--profile triton up --build --wait" in text
