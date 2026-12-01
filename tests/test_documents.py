"""The committed documents match the results, and their plain statements are true."""

import json
from pathlib import Path

import pytest

from nmt.documents import (
    DOCUMENTS,
    FACTS,
    averaging_p_values,
    check_documents,
    comet_effect,
    comparison,
    latency_pairs,
    latency_ratios,
    metric_agreement,
    models_below_target,
    read,
    slower_beyond_spread,
    teacher_bleu_change,
)

ROOT = Path(__file__).parents[1]


@pytest.fixture(autouse=True)
def at_the_root(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(ROOT)


def test_every_document_matches_its_template_and_the_results() -> None:
    assert check_documents() == []


def test_a_changed_document_is_reported(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    changed = tmp_path / "README.md"
    changed.write_text((ROOT / "README.md").read_text().replace("chrF++", "chrF", 1))
    monkeypatch.setitem(DOCUMENTS, "README.md", str(changed))

    assert any("differs" in problem for problem in check_documents())


def test_the_32k_advantage_of_unigram_is_reversed_in_bleu() -> None:
    found = comparison("rq1", vocab_size=32000)

    assert found["supported"] and found["chrf_delta"] > 0
    assert found["bleu_delta"] < 0 and found["bleu_p"] < 0.001
    others = [comparison("rq1", vocab_size=size) for size in (8000, 16000)]
    assert not any(entry["supported"] for entry in others)


def test_two_of_the_three_expectations_did_not_hold() -> None:
    expectations = read("rq4")["expectations"]

    assert expectations["int8_loses_little"]["holds"] is True
    students = expectations["shallow_decoders_keep_quality"]["students"]
    assert [entry["holds"] for entry in students] == [False, False]
    # They met the latency condition, so quality is what failed.
    limit = expectations["shallow_decoders_keep_quality"]["latency_ratio"]
    assert all(entry["latency_ratio"] <= limit for entry in students)
    assert expectations["smallest_loses_most"]["holds"] is False
    assert expectations["smallest_loses_most"]["largest_loss"].startswith("student 6+1")


def test_the_teacher_differs_from_the_planned_one_in_dropout_and_updates() -> None:
    check = read("teacher_check")
    baseline = read(f"results/runs/{check['baseline']}.json")
    teacher = read("teacher")

    assert check["teacher"] == teacher["name"]
    assert teacher["updates"] != baseline["updates"]
    dropouts = [run["training"]["config"]["model"]["dropout"] for run in (teacher, baseline)]
    assert dropouts[0] != dropouts[1]


def test_beam_output_missed_the_target_for_three_models_while_greedy_matched() -> None:
    models = read("equivalence")["models"]

    assert models_below_target() == 3 and len(models) == 4
    assert FACTS["greedy_min"]() == FACTS["equivalence_sentences"]()


def test_distillation_helped_two_students_only() -> None:
    effects = {e["student"]: e for e in read("students")["distilled_against_real"]}

    for student in ("3x3-d256", "6x1-d512"):
        assert effects[student]["chrf_delta"] > 0 and effects[student]["chrf_p"] < 0.001
        assert effects[student]["bleu_delta"] > 0 and effects[student]["bleu_p"] < 0.001
    deeper = effects["6x2-d512"]
    assert deeper["chrf_delta"] < 0 < deeper["bleu_delta"] and deeper["chrf_p"] > 0.01


def test_no_larger_vocabulary_beat_the_smallest_on_the_test_set() -> None:
    rows = read("analysis")["research_questions"]["rq3"]["points"]
    score = {row["tokenizer"]: row["test_chrf"] for row in rows}

    for kind in ("bpe", "unigram"):
        for size in (16000, 32000):
            assert score[f"{kind}_{size}"] <= score[f"{kind}_8000"] + 0.0005


def test_the_latency_statements_hold_beyond_the_spread() -> None:
    rows = {(r["model"], r["engine"]): r for r in read("rq4")["rows"]}

    def faster(a: tuple, b: tuple) -> bool:
        gap = rows[b]["p50_ms"] - rows[a]["p50_ms"]
        return gap > max(rows[a]["p50_range_ms"], rows[b]["p50_range_ms"])

    models = {model for model, _ in rows}
    for model in models:
        assert faster((model, "ct2-float32"), (model, "pytorch-fp32"))
        for engine in ("ct2-float16", "ct2-int8", "ct2-int8_float16"):
            assert not faster((model, engine), (model, "ct2-float32"))
    ordered = sorted((rows[model, "ct2-float32"] for model in models), key=lambda r: r["p50_ms"])
    layers = [row["decoder_layers"] for row in ordered]
    assert layers == sorted(layers)


def test_batching_served_about_ten_times_the_requests_and_none_failed() -> None:
    for mode in ("rps_student_micro_64", "rps_student_triton_64"):
        assert 9 < FACTS[mode]() / FACTS["rps_student_none_64"]() < 12
    assert FACTS["load_failures"]() == 0


def test_concurrent_answers_varied_only_with_quantized_weights() -> None:
    identity = read("identity")

    assert identity["required_passed"] is True
    assert FACTS["concurrent_min"]() < identity["sentences"]
    for check in identity["checks"]:
        if check["compute_type"] == "float32":
            matches = {entry["concurrent"]["identical"] for entry in check["modes"]}
            assert matches == {identity["sentences"]}


def test_the_two_bpe_differences_are_the_seed_pair_and_the_means() -> None:
    first_seeds = FACTS["bpe_16k_32k"]()
    runs = {
        name: read(f"results/runs/{name}.json")
        for name in ("bpe_16000-d0.1-s1", "bpe_32000-d0.1-s1")
    }
    scores = [run["test"]["metrics"]["chrf"]["score"] for run in runs.values()]

    assert first_seeds == pytest.approx(scores[1] - scores[0])
    seeds = [read(f"results/runs/bpe_16000-d0.1-s{n}.json") for n in (1, 2, 3)]
    mean = sum(run["test"]["metrics"]["chrf"]["score"] for run in seeds) / 3
    assert FACTS["bpe_16k_32k_means"]() == pytest.approx(scores[1] - mean)


def test_int8_float16_is_about_four_times_smaller_and_slower_than_float32() -> None:
    pairs = latency_pairs("ct2-int8_float16")

    assert len(pairs) == 4
    for small, base in pairs:
        assert 3.5 < base["size_mb"] / small["size_mb"] < 4.5
        assert small["p50_ms"] > base["p50_ms"]
    assert 0 < slower_beyond_spread("ct2-int8_float16") <= len(pairs)


def test_the_metrics_agree_on_the_top_three_and_differ_where_stated() -> None:
    rows = read("comet_analysis")["systems"]
    for metric in ("comet", "chrf", "bleu"):
        top = sorted(rows, key=lambda r: r[f"{metric}_rank"])[:3]
        assert [r["system"] for r in top] == [
            "nllb-200-distilled-600M",
            "opus-mt-tr-en",
            read("students")["teacher"],
        ]
    (pair,) = metric_agreement("comet", "chrf")["ordered_differently"]
    assert all("6x2" in name for name in pair)
    for pair in metric_agreement("comet", "bleu")["ordered_differently"]:
        sizes = sorted(name.split("-")[1] for name in pair)
        assert sizes == ["3x3", "6x1"]
    ranks = {r["system"]: r["bleu_rank"] for r in rows}
    for data in ("kd", "real"):
        small, deep = (
            next(v for k, v in ranks.items() if k.startswith(f"{data}-{size}"))
            for size in ("3x3", "6x1")
        )
        assert deep < small


def test_comet_leaves_the_picture_of_distillation_unchanged() -> None:
    for student in ("3x3-d256", "6x1-d512"):
        effect = comet_effect(student)
        assert effect["comet_delta"] > 0 and effect["comet_p"] < 0.001
        assert effect["chrf_delta"] > 0 and effect["bleu_delta"] > 0
    assert comet_effect("6x2-d512")["comet_p"] > 0.05


def test_averaging_is_a_separate_run_and_shows_no_detected_gain() -> None:
    summary = read("averaging")
    run = read("averaging_run")
    teacher = read("teacher")

    assert summary["run"] == run["name"] != teacher["name"]
    assert run["checkpoint"]["sha256"] != teacher["checkpoint"]["sha256"]
    for key in ("model", "optimizer", "max_tokens", "seed", "updates"):
        assert run["training"]["config"][key] == teacher["training"]["config"][key]
    assert min(averaging_p_values()) > 0.05
    averages = [s for s in summary["systems"] if s["name"] != "final"]
    scores = {len(s["averaged"]): s["valid"]["metrics"]["chrf"]["score"] for s in averages}
    assert summary["chosen_count"] == max(scores, key=scores.get)
    assert run["valid"]["metrics"]["chrf"]["score"] > max(scores.values())
    tested = {s["name"] for s in summary["systems"] if s["test"]}
    assert tested == {"final", f"average-{summary['chosen_count']}"}


def test_the_error_examples_of_the_report_are_labelled_as_described() -> None:
    labels = json.loads(Path("docs/error_annotations.json").read_text(encoding="utf-8"))
    entries = {entry["line"]: entry for entry in labels["annotations"]}
    summary = read("errors")

    assert summary["categories"][0]["category"] == "LEX"
    assert summary["categories"][0]["sentences"] > summary["sentences"] / 2
    for line in (367, 484, 634):
        assert "MORPH" in entries[line]["categories"]
    for line in (318, 489):
        assert "told SETimes" in entries[line]["observation"]


def test_the_bleu_differences_named_beside_chrf_are_supported_by_the_tests() -> None:
    assert FACTS["unigram16k_bleu"]() > 0 and comparison("rq1", vocab_size=16000)["bleu_p"] < 0.01
    assert FACTS["bpe_8k_16k_bleu"]() < 0 and FACTS["bpe_8k_16k_bleu_p"]() == "<0.001"
    for size in (8000, 16000):
        assert comparison("rq1", vocab_size=size)["chrf_p"] > 0.05


def test_the_latency_shares_of_the_conclusion_hold() -> None:
    float32 = latency_ratios("ct2-float32")
    quantized = latency_ratios("ct2-int8_float16")

    assert len(float32) == len(quantized) == 4
    assert max(float32) < 0.5
    assert all(small > base for small, base in zip(quantized, float32, strict=True))
    assert max(quantized) < 1
    assert teacher_bleu_change("ct2-float32") < 0
    rows = read("rq4")["rows"]
    for model in {row["model"] for row in rows}:
        scores = {r["engine"]: r["test_chrf"] for r in rows if r["model"] == model}
        assert scores["ct2-float32"] >= scores["pytorch-fp32"]
