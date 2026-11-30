from pathlib import Path

import pytest

from nmt.readme import durations_table, load_test_time, table, training_time

ROOT = Path(__file__).parents[1]


def test_times_are_sums_of_what_the_results_record() -> None:
    runs = [{"training": {"train_seconds": 1800}}, {"training": {"train_seconds": 5400}}]
    server = {"rows": [{}, {}], "warmup_seconds": 10, "measured_seconds": 890}

    assert training_time(runs) == "2.0 h of training (2 runs), plus evaluation"
    assert training_time(runs[:1]).startswith("0.5 h of training (1 run)")
    assert load_test_time([server, server]) == ("over 1.0 h (2 server runs and the identity check)")


def test_every_make_target_of_the_table_exists(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(ROOT)
    makefile = (ROOT / "Makefile").read_text()

    rows = durations_table().splitlines()[2:]

    assert any("make distill" in row for row in rows)
    for row in rows:
        target = row.split("`")[1].removeprefix("make ")
        assert f"\n{target}:" in makefile, target


def test_tables_are_markdown() -> None:
    assert table(["a", "b"], [["1", "2"]]) == "| a | b |\n|---|---|\n| 1 | 2 |"
