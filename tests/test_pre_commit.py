from pathlib import Path

import yaml

ROOT = Path(__file__).parents[1]


def test_pre_commit_runs_the_locked_ruff() -> None:
    config = yaml.safe_load((ROOT / ".pre-commit-config.yaml").read_text())

    (repository,) = config["repos"]
    assert repository["repo"] == "local"
    assert all(hook["entry"].startswith("uv run --locked ruff ") for hook in repository["hooks"])
