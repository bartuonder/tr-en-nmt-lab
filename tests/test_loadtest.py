import itertools
import json
from pathlib import Path

import pytest

from fastapi_app.app import TranslateRequest
from loadtest.identity import chunks, identical, offline
from loadtest.measure import locust_command, summarize
from loadtest.report import comparisons, markdown, separated, summarize_repeats, write_csv
from loadtest.run import mode_order
from loadtest.stack import COMPOSE_FILE, compose_command, mode_environment
from loadtest.targets import MODES, batch_counters, request_body, translations


def test_each_server_is_asked_in_its_own_format() -> None:
    fastapi = request_body("fastapi", ["a", "b"])
    assert TranslateRequest(**fastapi).sentences == ["a", "b"]
    (tensor,) = request_body("triton", ["a", "b"])["inputs"]
    assert tensor == {"name": "text", "shape": [2, 1], "datatype": "BYTES", "data": ["a", "b"]}
    assert translations("fastapi", {"translations": ["x"], "model": "m"}) == ["x"]
    answer = {"outputs": [{"name": "translation", "data": ["x", "y"]}]}
    assert translations("triton", answer) == ["x", "y"]


def test_there_are_three_modes_of_two_services() -> None:
    assert list(MODES) == ["fastapi-none", "fastapi-micro", "triton"]
    assert MODES["fastapi-none"].environment == {"NMT_BATCHING": "none"}
    assert MODES["fastapi-micro"].environment == {"NMT_BATCHING": "micro"}
    assert MODES["triton"].service == "triton"


def test_settings_of_the_caller_do_not_reach_a_server(tmp_path: Path) -> None:
    base = {"PATH": "/bin", "NMT_BATCHING": "micro", "NMT_MAX_BATCH": "1", "NMT_BUNDLES": "/x"}

    environment = mode_environment(MODES["fastapi-none"], "teacher", tmp_path, base)

    assert environment == {
        "PATH": "/bin",
        "NMT_BATCHING": "none",
        "NMT_MODEL": "teacher",
        "NMT_BUNDLES": str(tmp_path.resolve()),
    }
    assert "NMT_BUNDLES" not in mode_environment(MODES["triton"], "student", None, base)


def test_compose_runs_one_profile_of_the_shipped_file() -> None:
    command = compose_command("triton", "down")

    assert command == ["docker", "compose", "-f", str(COMPOSE_FILE), "--profile", "triton", "down"]
    assert COMPOSE_FILE.is_file()


def test_only_requests_completed_in_the_window_count() -> None:
    records = [
        (4.9, 1000.0, True),
        (5.0, 10.0, True),
        (6.0, 20.0, True),
        (7.0, 30.0, False),
        (14.9, 40.0, True),
        (15.0, 1000.0, True),
    ]

    result = summarize(records, warmup=5, duration=10)

    assert result["requests"] == 4 and result["failures"] == 1
    assert result["error_rate"] == 0.25
    assert result["rps"] == pytest.approx(0.3)
    # Failed requests do not enter the latencies.
    assert result["p50_ms"] == 20 and result["p99_ms"] == pytest.approx(39.6)


def test_a_window_without_requests_has_no_latency() -> None:
    result = summarize([], warmup=1, duration=1)

    assert result["rps"] == 0 and result["p50_ms"] is None and result["error_rate"] is None


def test_locust_runs_headless_with_all_users_at_once() -> None:
    command = locust_command(16, 70, "http://127.0.0.1:8000")

    pairs = dict(itertools.pairwise(command))
    assert "--headless" in command
    assert pairs["--users"] == pairs["--spawn-rate"] == "16"
    assert pairs["--run-time"] == "70s"


def test_modes_take_turns_in_going_first() -> None:
    modes = ["a", "b", "c"]

    assert [mode_order(modes, r) for r in (1, 2, 3)] == [
        ["a", "b", "c"],
        ["b", "c", "a"],
        ["c", "a", "b"],
    ]


def test_batch_counters_are_read_from_both_servers() -> None:
    fastapi = "# HELP nmt_batch_size x\nnmt_batch_size_count 4.0\nnmt_batch_size_sum 10.0\n"
    triton = (
        'nv_inference_count{model="translator",version="1"} 30\n'
        'nv_inference_exec_count{model="translator",version="1"} 5\n'
    )

    assert batch_counters("fastapi", fastapi) == (10, 4)
    assert batch_counters("triton", triton) == (30, 5)


def test_expected_answers_follow_the_batches() -> None:
    class Marking:
        def translate(self, lines: list[str]) -> list[str]:
            return [f"{line}/{len(lines)}" for line in lines]

    expected = offline(Marking(), ["a", "b", "c"], 2)

    assert expected["one_by_one"] == expected["concurrent"] == ["a/1", "b/1", "c/1"]
    assert expected["fixed_requests"] == ["a/2", "b/2", "c/1"]
    assert chunks(["a", "b", "c"], 2) == [["a", "b"], ["c"]]
    assert identical(["a", "b"], ["a", "x"]) == 1


def server_run(model: str, mode: str, repeat: int, rps: float) -> dict:
    rows = [
        {
            "concurrency": users,
            "requests": 100,
            "failures": 0,
            "error_rate": 0.0,
            "rps": rps * users + repeat,
            "p50_ms": 1000 / rps + repeat,
            "p95_ms": 2000 / rps,
            "p99_ms": 3000 / rps,
            "mean_batch_sentences": 1.5,
            "gpu": {"peak_vram_gib": 0.5},
            "load_generator_cpu_warning": False,
        }
        for users in (1, 16)
    ]
    return {
        "model": model,
        "served_model": f"{model}-x",
        "compute_type": "int8_float16",
        "mode": mode,
        "repeat": repeat,
        "device": {"name": "GPU", "driver": "1"},
        "warmup_seconds": 10,
        "measured_seconds": 60,
        "rows": rows,
    }


@pytest.fixture(scope="module")
def results() -> list[dict]:
    speeds = {"fastapi-none": 20.0, "fastapi-micro": 60.0, "triton": 60.5}
    return [
        server_run(model, mode, repeat, rps * factor)
        for model, factor in (("student", 1.0), ("teacher", 0.5))
        for mode, rps in speeds.items()
        for repeat in (1, 2, 3)
    ]


def test_repeats_are_summarized_by_median_and_range(results: list[dict]) -> None:
    summary = summarize_repeats(results, 3)

    value = summary["student", "fastapi-none", 1]["rps"]
    assert value == {"median": 22.0, "low": 21.0, "high": 23.0}
    assert summary["student", "triton", 16]["gpu_gib"]["median"] == 0.5


def test_a_missing_repeat_is_an_error(results: list[dict]) -> None:
    with pytest.raises(ValueError, match="repeats"):
        summarize_repeats(results[1:], 3)


@pytest.mark.parametrize(
    ("a", "b", "expected"),
    [
        ((10, 9, 11), (20, 19, 21), True),
        # The difference of 10 does not exceed the range of 12.
        ((10, 9, 11), (20, 14, 26), False),
        ((10, 10, 10), (10, 10, 10), False),
    ],
)
def test_medians_are_separated_only_beyond_the_range(a: tuple, b: tuple, expected: bool) -> None:
    keys = ("median", "low", "high")

    assert separated(dict(zip(keys, a, strict=True)), dict(zip(keys, b, strict=True))) is expected


def test_only_separated_pairs_are_ranked(results: list[dict]) -> None:
    found = comparisons(summarize_repeats(results, 3))

    def verdict(a: tuple, b: tuple, measure: str):
        return next(c["better"] for c in found if (c["a"], c["b"], c["measure"]) == (a, b, measure))

    none, micro, triton = (("student", mode, 1) for mode in MODES)
    assert verdict(none, micro, "rps") == micro
    # Half a request per second apart, with a range of two.
    assert verdict(micro, triton, "rps") is None
    assert verdict(none, micro, "p50_ms") == micro
    teacher = ("teacher", "fastapi-none", 1)
    assert verdict(none, teacher, "rps") == none


def test_the_report_states_identity_and_unseparated_differences(
    tmp_path: Path, results: list[dict]
) -> None:
    entry = {
        scenario: {"identical": count}
        for scenario, count in (("one_by_one", 200), ("fixed_requests", 200), ("concurrent", 190))
    }
    identity = {
        "sentences": 200,
        "request_size": 16,
        "clients": 16,
        "required_passed": True,
        "checks": [
            {
                "model": "student",
                "compute_type": "int8_float16",
                "modes": [{"mode": mode, **entry} for mode in MODES],
            }
        ],
    }
    summary = summarize_repeats(results, 3)

    text = markdown(summary, results, identity)
    write_csv(tmp_path / "load.csv", summary)

    json.dumps(comparisons(summary))
    assert "| student | 1 | micro > none, triton > none |" in text
    assert "| student vs teacher | micro | 16 | student | student |" in text
    for expected in ("190/200", "depends on which sentences", "### Teacher", "22.0 ("):
        assert expected in text
    assert "None" not in text
    assert len((tmp_path / "load.csv").read_text().splitlines()) == 1 + 2 * 3 * 2
