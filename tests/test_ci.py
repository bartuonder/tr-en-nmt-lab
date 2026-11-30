from pathlib import Path

import yaml

ROOT = Path(__file__).parents[1]


def workflow() -> dict:
    return yaml.safe_load((ROOT / ".github" / "workflows" / "ci.yml").read_text())


def commands(job: str) -> list[str]:
    return [step["run"] for step in workflow()["jobs"][job]["steps"] if "run" in step]


def test_checks_run_lint_tests_and_the_smoke_training_on_cpu() -> None:
    assert commands("check") == ["make setup", "make lint", "make test", "make smoke"]
    assert workflow()["jobs"]["check"]["env"]["TORCH_GROUP"] == "cpu"


def test_the_image_is_built_and_nothing_is_published() -> None:
    steps = commands("image")

    assert any(step.startswith("docker build ") for step in steps)
    every = "\n".join(commands("check") + steps)
    assert "push" not in every and "login" not in every
    assert workflow()["permissions"] == {"contents": "read"}


def test_actions_are_pinned_by_commit() -> None:
    for job in workflow()["jobs"].values():
        for step in job["steps"]:
            if "uses" in step:
                reference = step["uses"].split("@")[1]
                assert len(reference) == 40 and int(reference, 16) >= 0
