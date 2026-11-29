import json
from pathlib import Path

import pytest

from nmt.tracking import Tracker, record_session


def records(run_dir: Path) -> list[dict]:
    return [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text().splitlines()]


def test_metrics_are_appended_as_json_lines(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    for update in (1, 2):
        tracker = Tracker(tmp_path, "disabled")
        tracker.log("train", update, {"loss": 0.5 / update, "tokens": 100})
        tracker.close()

    assert records(tmp_path) == [
        {"kind": "train", "update": 1, "loss": 0.5, "tokens": 100},
        {"kind": "train", "update": 2, "loss": 0.25, "tokens": 100},
    ]
    assert tracker.wandb_id is None
    printed = capsys.readouterr().out
    assert "loss=0.2500" in printed and "tokens=100" in printed
    assert (tmp_path / "train.log").read_text() == printed


def test_offline_wandb_stays_inside_the_run_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in ("WANDB_CACHE_DIR", "WANDB_CONFIG_DIR", "WANDB_DATA_DIR", "WANDB_MODE"):
        monkeypatch.delenv(name, raising=False)

    tracker = Tracker(tmp_path, "offline", project="test", config={"seed": 1})
    tracker.log("train", 1, {"loss": 1.0})
    run_id = tracker.wandb_id
    tracker.close()

    (run,) = (tmp_path / "wandb").glob("offline-run-*")
    assert run_id and run.name.endswith(run_id)
    assert list(run.glob("*.wandb"))


def test_sessions_accumulate_in_the_run_record(tmp_path: Path) -> None:
    record_session(tmp_path, {"seed": 1}, {"git_commit": "a"})
    record_session(tmp_path, {"seed": 1}, {"git_commit": "b"})

    record = json.loads((tmp_path / "run.json").read_text())
    assert record["seed"] == 1
    assert [session["git_commit"] for session in record["sessions"]] == ["a", "b"]
