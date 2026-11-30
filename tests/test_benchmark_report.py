import csv
import json
import random
from pathlib import Path

import pytest

from nmt.benchmark_report import (
    expectations,
    markdown_benchmark,
    pareto_figure,
    pareto_front,
    resolved_faster,
    table,
    write_csv,
)
from nmt.evaluate import score
from nmt.files import sha256_file, write_lines

WORDS = [
    "the",
    "minister",
    "said",
    "talks",
    "will",
    "continue",
    "next",
    "week",
    "after",
    "a",
    "meeting",
    "in",
    "the",
    "city",
]
ENGINES = ("pytorch-fp32", "ct2-float32", "ct2-int8")
# name: layers, model size, output quality, p50 latency in ms
MODELS = {
    "teacher": ((6, 6, 512), 0.9, 40.0),
    "kd-6x1": ((6, 1, 512), 0.9, 20.0),
    "kd-3x3": ((3, 3, 256), 0.4, 25.0),
}


@pytest.fixture(scope="module")
def variants(tmp_path_factory: pytest.TempPathFactory) -> list[dict]:
    directory = tmp_path_factory.mktemp("variants")
    rng = random.Random(0)
    references = [" ".join(rng.choices(WORDS, k=8)) for _ in range(150)]
    write_lines(directory / "ref.en", references)
    results = []
    for name, ((encoder, decoder, dim), quality, latency) in MODELS.items():
        # The same output in every engine, so that only the model changes quality.
        rng = random.Random(name)
        outputs = [
            line if rng.random() < quality else " ".join(rng.choices(WORDS, k=8))
            for line in references
        ]
        path = directory / f"{name}.hyp"
        write_lines(path, outputs)
        for engine in ENGINES:
            p50 = latency * {"pytorch-fp32": 4.0, "ct2-float32": 1.0, "ct2-int8": 1.1}[engine]
            gpu = {"peak_vram_gib": 0.5, "sm_clock_mhz_median": 2000}
            results.append(
                {
                    "model": name,
                    "engine": engine,
                    "layers": {"encoder": encoder, "decoder": decoder, "d_model": dim},
                    "parameters": 1_000_000,
                    "size_bytes": 4_000_000 if engine != "ct2-int8" else 1_000_000,
                    "decode": {"length_penalty": 1.5, "beam_size": 5},
                    "latency": {"p50_ms": p50, "p95_ms": 2 * p50, "gpu": gpu, "passes": 3}
                    | {"sentences": 200, "p50_ms_per_pass": [0.9 * p50, p50, 1.2 * p50]},
                    "throughput": [
                        {
                            "batch_size": 8,
                            "sentences": 100,
                            "sentences_per_second": 1000 / p50,
                            "output_tokens_per_second": 9000 / p50,
                            "seconds": [1.0, 1.1, 1.5],
                            "gpu": None,
                        }
                    ],
                    "torch_peak_reserved_gib": None,
                    "quality": {
                        "metrics": score(outputs, references),
                        "reference": str(directory / "ref.en"),
                        "reference_sha256": sha256_file(directory / "ref.en"),
                        "hypotheses": str(path),
                        "hypotheses_sha256": sha256_file(path),
                    },
                    "device": {"name": "cpu"},
                    **(
                        {"compute_type": engine.removeprefix("ct2-")}
                        if engine.startswith("ct2")
                        else {}
                    ),
                    "settings": {"patience": 2.0, "batch_sizes": [8], "throughput_repeats": 3}
                    | {"warmup_sentences": 20},
                }
            )
    return results


@pytest.fixture(scope="module")
def rows(variants: list[dict]) -> list[dict]:
    return table(variants, "teacher")


def row(rows: list[dict], model: str, engine: str) -> dict:
    return next(r for r in rows if r["model"] == model and r["engine"] == engine)


def test_losses_are_measured_against_the_teacher_in_ctranslate2(rows: list[dict]) -> None:
    reference = row(rows, "teacher", "ct2-float32")
    assert reference["chrf_loss"] is None and reference["chrf_p"] is None
    small = row(rows, "kd-3x3", "ct2-float32")
    assert small["chrf_loss"] == pytest.approx(reference["test_chrf"] - small["test_chrf"])
    assert small["p50_saved_ms"] == pytest.approx(15)
    assert small["latency_ratio"] == pytest.approx(25 / 40)
    assert small["latency_resolved"] is True
    assert small["chrf_loss_per_10ms_saved"] == pytest.approx(small["chrf_loss"] / 1.5)
    assert small["loss_detected"] is True


def test_the_spread_of_repeated_timings_is_reported(rows: list[dict]) -> None:
    first = rows[0]

    assert first["p50_pass_spread"] == pytest.approx(0.3)
    assert first["throughput_repeat_spread"] == pytest.approx(0.5 / 1.1)
    assert first["sm_clock_mhz_median"] == 2000


def test_the_measure_is_undefined_where_nothing_is_saved(rows: list[dict]) -> None:
    slower = row(rows, "teacher", "pytorch-fp32")

    assert slower["p50_saved_ms"] == pytest.approx(-120)
    assert slower["chrf_loss_per_10ms_saved"] is None
    assert slower["chrf_loss"] == 0 and slower["loss_detected"] is False


def test_the_measure_is_not_given_for_a_saving_within_the_spread(variants: list[dict]) -> None:
    changed = [json.loads(json.dumps(variant)) for variant in variants]
    for variant in changed:
        if variant["model"] == "kd-3x3" and variant["engine"] == "ct2-float32":
            # 15 ms are saved, but the passes of this variant lie 20 ms apart.
            variant["latency"]["p50_ms_per_pass"] = [15.0, 25.0, 35.0]

    small = row(table(changed, "teacher"), "kd-3x3", "ct2-float32")

    assert small["latency_resolved"] is False
    assert small["p50_saved_ms"] == pytest.approx(15)
    assert small["chrf_loss_per_10ms_saved"] is None


def test_expectations_are_read_by_their_thresholds(rows: list[dict]) -> None:
    read = expectations(rows, "teacher")

    assert read["int8_loses_little"]["holds"] is True
    assert len(read["int8_loses_little"]["variants"]) == 3
    students = read["shallow_decoders_keep_quality"]["students"]
    assert [entry["model"] for entry in students] == ["student 6+1 d512"]
    assert students[0]["latency_ratio"] == pytest.approx(0.5)
    assert students[0]["holds"] is (students[0]["chrf_loss"] < 1.0)
    assert read["smallest_loses_most"]["holds"] is True
    assert read["smallest_loses_most"]["largest_loss"] == "student 3+3 d256"


def test_a_slow_student_does_not_meet_the_expectation(rows: list[dict]) -> None:
    changed = [r | {"latency_ratio": 0.8} if r["model"] == "kd-6x1" else r for r in rows]

    read = expectations(changed, "teacher")

    assert read["shallow_decoders_keep_quality"]["students"][0]["holds"] is False


def point(name: str, chrf: float, p50: float, spread: float) -> dict:
    return {"model": name, "test_chrf": chrf, "p50_ms": p50, "p50_range_ms": spread}


@pytest.mark.parametrize(
    ("first", "second", "faster"),
    [
        ((20.0, 2.0), (30.0, 2.0), True),
        # The gap must exceed the larger of the two ranges.
        ((20.0, 2.0), (30.0, 10.0), False),
        ((20.0, 12.0), (30.0, 2.0), False),
        ((30.0, 1.0), (20.0, 1.0), False),
    ],
)
def test_latencies_are_ordered_only_beyond_the_spread(
    first: tuple, second: tuple, faster: bool
) -> None:
    a, b = point("a", 1, *first), point("b", 1, *second)

    assert resolved_faster(a, b) is faster


def test_a_variant_is_dominated_only_by_a_resolvably_faster_one() -> None:
    slow = point("slow", 40.0, 50.0, 2.0)
    fast = point("fast", 41.0, 20.0, 2.0)
    near = point("near", 41.5, 21.0, 4.0)
    best = point("best", 45.0, 90.0, 2.0)

    front = [row["model"] for row in pareto_front([slow, fast, near, best])]

    # "near" is better than "fast" and not resolvably slower, so both stay.
    assert front == ["fast", "near", "best"]


def test_all_files_are_written_from_the_results(
    tmp_path: Path, variants: list[dict], rows: list[dict]
) -> None:
    equivalence = {
        "models": [
            {
                "model": "teacher",
                "sentences": 200,
                "max_log_probability_difference": 2.5e-5,
                "max_blocked_probability": 3.0e-9,
                "comparisons": [
                    {
                        "setting": "selected_default_patience",
                        "quantization": "float32",
                        "beam_size": 5,
                        "length_penalty": 1.5,
                        "patience": 1.0,
                        "identical": 150,
                    }
                ],
            }
        ]
    }
    read = expectations(rows, "teacher")

    write_csv(tmp_path / "benchmark.csv", rows)
    figure = pareto_figure(tmp_path / "pareto.png", rows)
    text = markdown_benchmark(rows, read, equivalence, variants, "pareto.png")

    json.dumps({"rows": rows, "expectations": read})
    with (tmp_path / "benchmark.csv").open() as handle:
        assert len(list(csv.DictReader(handle))) == 9
    assert figure.read_bytes().startswith(b"\x89PNG")
    for expected in (
        "## RQ4",
        "## Conversion check",
        "150/200",
        "no fallback",
        "holds",
        "differs by 30% of its value",
        "2000 to 2000 MHz",
        "Latency resolved",
    ):
        assert expected in text
    assert "None" not in text
