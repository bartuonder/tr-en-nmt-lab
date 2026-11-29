import json
from pathlib import Path

from nmt.wmt16 import PINNED, update_readme

ROOT = Path(__file__).parents[1]


def load(name: str) -> dict:
    return json.loads((ROOT / "results" / name).read_text(encoding="utf-8"))


def test_data_readme_matches_the_recorded_statistics(tmp_path: Path) -> None:
    readme = (ROOT / "data" / "README.md").read_text(encoding="utf-8")
    regenerated = tmp_path / "README.md"
    regenerated.write_text(readme, encoding="utf-8")

    update_readme(regenerated, load("data_stats.json"))

    assert regenerated.read_text(encoding="utf-8") == readme


def test_data_statistics_come_from_the_pinned_sources() -> None:
    stats = load("data_stats.json")

    assert stats["sources"]["parquet_train"]["sha256"] == PINNED.parquet["train"].sha256
    assert stats["verification"]["valid_test_identical_to_official"]
    assert not stats["git_commit"].endswith("-dirty")


def test_data_statistics_add_up() -> None:
    train = load("data_stats.json")["splits"]["train"]

    assert train["before"]["pairs"] == train["after"]["pairs"] + sum(train["removed"].values())
