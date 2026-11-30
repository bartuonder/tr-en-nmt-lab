import json
from pathlib import Path

import pytest

from nmt.model import ModelConfig, Transformer, count_parameters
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


def test_tokenizers_were_trained_on_the_recorded_data() -> None:
    data, tokenizers = load("data_stats.json"), load("tokenizer_stats.json")

    for group in ("inputs", "valid_files"):
        for name, checksum in tokenizers[group].items():
            assert data["files"][name] == checksum
    assert not any(name.startswith("test") for name in tokenizers["valid_files"])
    assert not tokenizers["git_commit"].endswith("-dirty")


def test_every_tokenizer_of_the_study_is_recorded() -> None:
    names = [row["name"] for row in load("tokenizer_stats.json")["tokenizers"]]

    assert names == [
        f"{kind}_{size}" for kind in ("bpe", "unigram") for size in (8000, 16000, 32000)
    ]


def test_recorded_parameter_counts_match_the_model() -> None:
    stats = load("parameter_counts.json")

    for row in stats["parameters"]:
        config = ModelConfig(**stats["model"] | {"vocab_size": row["vocab_size"]})
        assert row["total"] == count_parameters(Transformer(config))
    assert not stats["git_commit"].endswith("-dirty")


def commits_in(value: object) -> list[str]:
    """Every recorded commit anywhere in a results file."""
    if isinstance(value, dict):
        found = [v for k, v in value.items() if k in ("git_commit", "evaluation_commit")]
        return found + [commit for v in value.values() for commit in commits_in(v)]
    if isinstance(value, list):
        return [commit for item in value for commit in commits_in(item)]
    return []


@pytest.mark.parametrize(
    "path", sorted((ROOT / "results").rglob("*.json")), ids=lambda p: p.relative_to(ROOT).as_posix()
)
def test_every_result_was_produced_by_committed_code(path: Path) -> None:
    for commit in commits_in(json.loads(path.read_text(encoding="utf-8"))):
        assert len(commit) == 40 and int(commit, 16) >= 0, commit
