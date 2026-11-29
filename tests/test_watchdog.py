import json
import os
import sys
import textwrap
import time
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path

import pytest
import yaml

from nmt import watchdog
from nmt.checkpoint import load_checkpoint
from nmt.train import TrainConfig, ValidationConfig, train
from nmt.watchdog import WatchdogConfig, read_restarts, run_supervised

QUICK = WatchdogConfig(stall_minutes=1.5 / 60, max_restarts=3, poll_seconds=0.1, grace_seconds=1)


def python(tmp_path: Path, body: str) -> list[str]:
    script = tmp_path / "job.py"
    header = "import os, signal, subprocess, sys, time\nfrom pathlib import Path\n"
    # `attempt` counts launches, so a job can fail a given number of times.
    header += f"root = Path({str(tmp_path)!r})\n"
    header += "count = root / 'attempts'\n"
    header += "attempt = int(count.read_text()) + 1 if count.exists() else 1\n"
    header += "count.write_text(str(attempt))\n"
    script.write_text(header + textwrap.dedent(body))
    return [sys.executable, str(script)]


def supervise(tmp_path: Path, command: list[str], config: WatchdogConfig = QUICK) -> bool:
    return run_supervised(
        command,
        console=tmp_path / "console.log",
        watched=[tmp_path / "progress.log"],
        restart_log=tmp_path / "restarts.jsonl",
        config=config,
        progress=lambda: 7,
    )


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    # A killed child that nobody has waited for yet is only a zombie.
    return Path(f"/proc/{pid}/stat").read_text().split(") ")[1][0] != "Z"


def attempts(tmp_path: Path) -> int:
    return int((tmp_path / "attempts").read_text())


def test_a_successful_job_runs_once(tmp_path: Path) -> None:
    assert supervise(tmp_path, python(tmp_path, "print('done')"))

    assert attempts(tmp_path) == 1
    assert read_restarts(tmp_path / "restarts.jsonl") == []
    assert (tmp_path / "console.log").read_text() == "done\n"


def test_a_job_that_keeps_logging_is_left_alone(tmp_path: Path) -> None:
    body = """
    for step in range(8):
        with open(root / "progress.log", "a") as log:
            log.write(f"{step}\\n")
        time.sleep(0.4)
    """

    assert supervise(tmp_path, python(tmp_path, body))

    assert attempts(tmp_path) == 1


def test_a_stalled_job_is_killed_and_started_again(tmp_path: Path) -> None:
    body = """
    (root / "progress.log").write_text(str(attempt))
    if attempt < 3:
        time.sleep(600)
    """
    started = time.monotonic()

    assert supervise(tmp_path, python(tmp_path, body))

    assert time.monotonic() - started < 30
    assert attempts(tmp_path) == 3
    restarts = read_restarts(tmp_path / "restarts.jsonl")
    assert [entry["restart"] for entry in restarts] == [1, 2]
    for entry in restarts:
        assert entry["action"] == "restart"
        assert entry["reason"].startswith("stalled: nothing logged for")
        assert entry["last_logged_update"] == 7
        assert entry["time"]


def test_a_crashed_job_is_started_again(tmp_path: Path) -> None:
    assert supervise(tmp_path, python(tmp_path, "sys.exit(3 if attempt == 1 else 0)"))

    (entry,) = read_restarts(tmp_path / "restarts.jsonl")
    assert entry["reason"] == "exit status 3"


def test_the_job_is_given_up_after_the_restart_limit(tmp_path: Path) -> None:
    command = python(tmp_path, "sys.exit(1)")

    assert not supervise(tmp_path, command)

    assert attempts(tmp_path) == 4
    entries = read_restarts(tmp_path / "restarts.jsonl")
    assert [entry["action"] for entry in entries] == ["restart"] * 3 + ["gave up"]
    # The limit holds for the job, not for one supervisor.
    assert not supervise(tmp_path, command)
    assert attempts(tmp_path) == 5


def test_children_of_a_stalled_job_are_killed_too(tmp_path: Path) -> None:
    body = """
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"])
    (root / "child").write_text(str(child.pid))
    time.sleep(600)
    """
    once = WatchdogConfig(stall_minutes=1.5 / 60, max_restarts=0, poll_seconds=0.1, grace_seconds=1)

    assert not supervise(tmp_path, python(tmp_path, body), once)

    assert not alive(int((tmp_path / "child").read_text()))


@pytest.mark.parametrize(
    "stubborn",
    ["signal.signal(signal.SIGTERM, signal.SIG_IGN)", "os.kill(os.getpid(), signal.SIGSTOP)"],
)
def test_a_job_that_ignores_termination_is_killed(tmp_path: Path, stubborn: str) -> None:
    body = f"""
    (root / "pid").write_text(str(os.getpid()))
    {stubborn}
    time.sleep(600)
    """
    once = WatchdogConfig(stall_minutes=1.5 / 60, max_restarts=0, poll_seconds=0.1, grace_seconds=1)

    assert not supervise(tmp_path, python(tmp_path, body), once)

    assert not alive(int((tmp_path / "pid").read_text()))


def test_interrupting_the_supervisor_stops_the_job(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    command = python(tmp_path, "(root / 'pid').write_text(str(os.getpid()))\ntime.sleep(600)")
    original = watchdog._stamp

    def interrupted(paths: list[Path]) -> object:
        if (tmp_path / "pid").exists() and (tmp_path / "pid").read_text():
            raise KeyboardInterrupt
        return original(paths)

    monkeypatch.setattr(watchdog, "_stamp", interrupted)

    with pytest.raises(KeyboardInterrupt):
        supervise(tmp_path, command)

    assert not alive(int((tmp_path / "pid").read_text()))
    assert read_restarts(tmp_path / "restarts.jsonl") == []


def test_a_frozen_training_run_is_resumed_to_the_same_weights(
    tmp_path: Path, toy_config: Callable[..., TrainConfig]
) -> None:
    validation = ValidationConfig(every=10, bleu_sentences=10, max_length=12)
    train(toy_config(tmp_path / "straight", updates=25, validation=validation))
    config = toy_config(tmp_path / "frozen", updates=25, validation=validation)
    path = tmp_path / "frozen.yaml"
    path.write_text(yaml.safe_dump(asdict(config)))
    # Training that stops itself once, in the middle of update 18, like a hung GPU call.
    body = f"""
    from nmt import train as training
    original, taken = training.BatchStream.next_batch, [0]
    def freeze(stream):
        taken[0] += 1
        if attempt == 1 and taken[0] == 18:
            os.kill(os.getpid(), signal.SIGSTOP)
        return original(stream)
    training.BatchStream.next_batch = freeze
    sys.argv = ["train", "--config", {str(path)!r}]
    training.main()
    """
    run_dir = tmp_path / "frozen"
    # Long enough for a slow machine to import the libraries before the first log line.
    patient = WatchdogConfig(stall_minutes=20 / 60, poll_seconds=0.5, grace_seconds=1)

    finished = run_supervised(
        python(tmp_path, body),
        console=tmp_path / "console.log",
        watched=[run_dir / "train.log", run_dir / "metrics.jsonl"],
        restart_log=run_dir / "restarts.jsonl",
        config=patient,
    )

    assert finished, (tmp_path / "console.log").read_text()[-3000:]
    assert [e["action"] for e in read_restarts(run_dir / "restarts.jsonl")] == ["restart"]
    sessions = json.loads((run_dir / "run.json").read_text())["sessions"]
    assert [session["start_update"] for session in sessions] == [0, 10]
    expected = load_checkpoint(tmp_path / "straight" / "checkpoints" / "last.pt")["model"]
    for name, value in load_checkpoint(run_dir / "checkpoints" / "last.pt")["model"].items():
        assert value.equal(expected[name]), name
