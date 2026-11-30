from pathlib import Path

import pytest

from nmt.readme import load_test_time, readme_blocks, replace_block, training_time, update_readme

ROOT = Path(__file__).parents[1]


def test_a_block_is_replaced_between_its_markers() -> None:
    text = "a\n<!-- x:begin -->\nold\n<!-- x:end -->\nb\n"

    assert replace_block(text, "x", "new") == "a\n<!-- x:begin -->\nnew\n<!-- x:end -->\nb\n"


def test_missing_markers_are_an_error() -> None:
    with pytest.raises(ValueError, match="'x'"):
        replace_block("<!-- x:begin -->", "x", "new")


def test_times_are_sums_of_what_the_results_record() -> None:
    runs = [{"training": {"train_seconds": 1800}}, {"training": {"train_seconds": 5400}}]
    server = {"rows": [{}, {}], "warmup_seconds": 10, "measured_seconds": 890}

    assert training_time(runs) == "2.0 h of training (2 runs), plus evaluation"
    assert training_time(runs[:1]).startswith("0.5 h of training (1 run)")
    assert load_test_time([server, server]) == ("over 1.0 h (2 server runs and the identity check)")


def test_the_readme_matches_the_results(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(ROOT)
    regenerated = tmp_path / "README.md"
    regenerated.write_text((ROOT / "README.md").read_text(encoding="utf-8"), encoding="utf-8")

    update_readme(regenerated)

    assert regenerated.read_text(encoding="utf-8") == (ROOT / "README.md").read_text("utf-8")
    assert "make distill" in readme_blocks()["durations"]


def test_every_make_target_of_the_table_exists(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(ROOT)
    makefile = (ROOT / "Makefile").read_text()

    rows = readme_blocks()["durations"].splitlines()[2:]

    for row in rows:
        target = row.split("`")[1].removeprefix("make ")
        assert f"\n{target}:" in makefile, target
