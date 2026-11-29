import json
from pathlib import Path

import pytest
import yaml

from nmt.report import summarize_run


def write_run(directory: Path) -> Path:
    (directory / "checkpoints").mkdir(parents=True)
    (directory / "checkpoints" / "last.pt").write_bytes(b"x" * 100)
    config = {"updates": 40, "validation": {"every": 20}, "max_tokens": 8}
    (directory / "config.yaml").write_text(yaml.safe_dump(config))
    run = {"seed": 1, "parameters": 123, "sessions": [{"git_commit": "abc", "start_update": 0}]}
    (directory / "run.json").write_text(json.dumps(run))
    summary = {"update": 40, "train_seconds": 9.0, "target_tokens": 4000, "best_bleu": 5.0}
    (directory / "summary.json").write_text(json.dumps(summary))

    def train(update: int, speed: float, tokens: float) -> dict:
        return {
            "kind": "train",
            "update": update,
            "updates_per_second": speed,
            "target_tokens_per_second": tokens,
            "tokens_per_second": 2 * tokens,
            "epoch": update / 100,
        }

    records = [
        train(10, 1.0, 10),  # warm-up interval, not representative
        {"kind": "valid", "update": 20, "seconds": 4.0, "bleu": 3.0},
        train(20, 100.0, 1),  # replaced by the record written after a resume
        train(20, 10.0, 1000),
        train(30, 5.0, 500),
        train(40, 10.0, 1000),
        {"kind": "valid", "update": 40, "seconds": 6.0, "bleu": 5.0},
    ]
    (directory / "metrics.jsonl").write_text("".join(f"{json.dumps(r)}\n" for r in records))
    return directory


def test_speed_leaves_out_the_warm_up_and_weights_by_time(tmp_path: Path) -> None:
    result = summarize_run(write_run(tmp_path / "run"))

    # 30 updates in 1 + 2 + 1 seconds; 1000 + 1000 + 1000 target tokens.
    assert result["updates_per_second"] == pytest.approx(7.5)
    assert result["target_tokens_per_second"] == pytest.approx(750)
    assert result["tokens_per_second"] == pytest.approx(1500)
    assert result["epochs"] == pytest.approx(0.4)
    assert result["validation"] == {
        "count": 2,
        "mean_seconds": 5.0,
        "final": {"kind": "valid", "update": 40, "seconds": 6.0, "bleu": 5.0},
    }
    assert result["summary"]["best_bleu"] == 5.0
    assert result["sessions"][0]["git_commit"] == "abc"
    assert result["checkpoint_bytes"] == {"last.pt": 100}


def test_planned_runs_are_extrapolated_with_their_validations(tmp_path: Path) -> None:
    result = summarize_run(write_run(tmp_path / "run"), plan=[27000])

    (row,) = result["extrapolation"]
    assert row["updates"] == 27000
    assert row["epochs"] == pytest.approx(270)
    assert row["training_hours"] == pytest.approx(1.0)
    assert row["validation_hours"] == pytest.approx(27000 / 20 * 5 / 3600)
    assert row["total_hours"] == pytest.approx(row["training_hours"] + row["validation_hours"])


def test_gpu_memory_comes_from_the_sampled_log(tmp_path: Path) -> None:
    log = tmp_path / "gpu.csv"
    log.write_text(
        "timestamp, memory.used [MiB], utilization.gpu [%]\n"
        "t0, 1000 MiB, 1 %\nt1, 7000 MiB, 90 %\nt2, 6500 MiB, 95 %\n"
    )

    result = summarize_run(write_run(tmp_path / "run"), gpu_log=log)

    assert result["gpu_memory_used_mib"] == {"first_sample": 1000, "max": 7000, "samples": 3}


def test_evaluation_results_are_included(tmp_path: Path) -> None:
    path = tmp_path / "test.json"
    path.write_text(json.dumps({"metrics": {"bleu": {"score": 1.0}}}))

    result = summarize_run(write_run(tmp_path / "run"), evaluations={"test": path})

    assert result["evaluations"]["test"]["metrics"]["bleu"]["score"] == 1.0


def test_a_run_that_did_not_finish_is_marked_incomplete(tmp_path: Path) -> None:
    run = write_run(tmp_path / "run")
    assert summarize_run(run)["completed"]
    (run / "summary.json").unlink()

    result = summarize_run(run)

    assert not result["completed"]
    assert result["summary"] is None
    assert result["updates"] == 40
