from pathlib import Path

from nmt.environment import describe_environment, installed_packages, wandb_runs
from nmt.files import sha256_file

ROOT = Path(__file__).parents[1]


def test_installed_packages_are_listed_with_versions() -> None:
    packages = installed_packages()

    assert packages["numpy"] and packages["sacrebleu"]
    assert list(packages) == sorted(packages)


def test_the_description_names_versions_and_the_lockfile() -> None:
    environment = describe_environment(ROOT / "uv.lock")

    assert environment["uv_lock_sha256"] == sha256_file(ROOT / "uv.lock")
    for key in ("python", "platform", "torch", "ctranslate2", "packages"):
        assert environment[key]


def test_wandb_ids_are_collected_per_run() -> None:
    results = [
        {"name": "b", "training": {"sessions": [{"wandb_id": "x"}, {"wandb_id": "y"}]}},
        {"name": "a", "training": {"sessions": [{"wandb_id": "z"}]}},
        {"name": "off", "training": {"sessions": [{"wandb_id": None}]}},
        {"name": "reference"},
    ]

    assert wandb_runs(results) == {"a": ["z"], "b": ["x", "y"]}
