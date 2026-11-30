import json
import random
from pathlib import Path

import pytest

from nmt.analysis import (
    analyse,
    bucket_label,
    compare,
    length_buckets,
    markdown_analysis,
    research_questions,
    sample_sentences,
    select_dropout,
    select_teacher,
    top_configurations,
    verdict,
)
from nmt.evaluate import score
from nmt.files import sha256_file, write_lines

SIZES = (8000, 16000, 32000)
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
# Share of sentences each system translates exactly.
QUALITY = {("bpe", 8000): 0.2, ("bpe", 16000): 0.8, ("bpe", 32000): 0.55}
QUALITY |= {("unigram", 8000): 0.22, ("unigram", 16000): 0.6, ("unigram", 32000): 0.5}


@pytest.fixture(scope="module")
def data(tmp_path_factory: pytest.TempPathFactory) -> Path:
    directory = tmp_path_factory.mktemp("analysis")
    rng = random.Random(0)
    references = [" ".join(rng.choices(WORDS, k=3 + i % 48)) for i in range(120)]
    write_lines(directory / "ref.en", references)
    write_lines(directory / "src.tr", references)
    return directory


def scored(data: Path, name: str, quality: float, seed: int) -> dict:
    rng = random.Random(seed)
    references = (data / "ref.en").read_text().splitlines()
    hypotheses = [
        line if rng.random() < quality else " ".join(rng.choices(WORDS, k=len(line.split())))
        for line in references
    ]
    output = data / f"{name}.hyp"
    write_lines(output, hypotheses)
    return {
        "source": str(data / "src.tr"),
        "source_sha256": sha256_file(data / "src.tr"),
        "reference": str(data / "ref.en"),
        "reference_sha256": sha256_file(data / "ref.en"),
        "metrics": score(hypotheses, references),
        "hypotheses": str(output),
        "hypotheses_sha256": sha256_file(output),
    }


def run(data: Path, kind: str, size: int, seed: int = 1, quality: float | None = None) -> dict:
    quality = QUALITY[kind, size] if quality is None else quality
    name = f"{kind}_{size}-d0.3-s{seed}"
    stable = SIZES.index(size) * 10 + (kind == "unigram") * 5 + seed
    return {
        "name": name,
        "tokenizer_name": f"{kind}_{size}",
        "model_type": kind,
        "vocab_size": size,
        "seed": seed,
        "dropout": 0.3,
        "parameters": 1,
        "fertility_source": {8000: 2.2, 16000: 1.9, 32000: 1.7}[size] - 0.01 * (kind == "unigram"),
        "curve": {
            "valid": [
                {"update": 1000, "nll": 3.0},
                {"update": 2000, "nll": 2.0 + size / 1e5},
                {"update": 3000, "nll": 2.5},
            ]
        },
        "valid": scored(data, f"{name}.valid", quality, stable),
        "test": scored(data, f"{name}.test", quality, stable + 100),
    }


@pytest.fixture(scope="module")
def runs(data: Path) -> list[dict]:
    return [run(data, kind, size) for kind in ("bpe", "unigram") for size in SIZES]


@pytest.fixture(scope="module")
def replicas(data: Path) -> list[dict]:
    return [
        run(data, "bpe", 16000, seed=2, quality=0.78),
        run(data, "bpe", 16000, seed=3, quality=0.82),
        run(data, "unigram", 16000, seed=2, quality=0.58),
        run(data, "unigram", 16000, seed=3, quality=0.62),
    ]


def test_top_configurations_are_ranked_on_validation(runs: list[dict]) -> None:
    assert top_configurations(runs, 2) == ["bpe_16000", "unigram_16000"]


def test_comparisons_use_the_stored_outputs(runs: list[dict]) -> None:
    better, worse = runs[1], runs[0]

    result = compare(worse, better, "test")

    expected = (
        better["test"]["metrics"]["chrf"]["score"] - worse["test"]["metrics"]["chrf"]["score"]
    )
    assert (result["a"], result["b"]) == (worse["name"], better["name"])
    assert result["chrf_delta"] == pytest.approx(expected)
    assert result["chrf_p"] < 0.01
    assert "bs:1000" in result["chrf_signature"]


def test_changed_outputs_are_noticed(data: Path) -> None:
    first, second = run(data, "bpe", 8000, seed=7), run(data, "bpe", 16000, seed=7)
    Path(second["test"]["hypotheses"]).write_text("edited\n" * 120)

    with pytest.raises(ValueError, match="checksum"):
        compare(first, second, "test")


@pytest.mark.parametrize(
    ("delta", "p", "expected"),
    [
        (3.0, 0.001, True),
        (-3.0, 0.001, True),
        (3.0, 0.02, False),
        (1.9, 0.001, False),
        (2.0, 0.001, False),
    ],
)
def test_a_difference_needs_both_the_test_and_the_seed_noise(
    delta: float, p: float, expected: bool
) -> None:
    result = verdict(delta, p, threshold=0.05 / 3, noise=1.0)

    assert result["supported"] is expected
    assert result["threshold"] == pytest.approx(0.05 / 3)


def test_research_questions_follow_the_plan(runs: list[dict], replicas: list[dict]) -> None:
    questions = research_questions(runs, noise=1.0)

    rq1 = questions["rq1"]
    assert [row["vocab_size"] for row in rq1] == list(SIZES)
    assert all(row["a"].startswith("bpe") and row["b"].startswith("unigram") for row in rq1)
    assert rq1[0]["threshold"] == pytest.approx(0.05 / 3)
    # 0.8 against 0.6 exact sentences at 16k is a large difference; 0.2 against 0.22 is not.
    assert rq1[1]["supported"] and not rq1[0]["supported"]
    rq2 = questions["rq2"]
    assert len(rq2["comparisons"]) == 6
    assert rq2["comparisons"][0]["threshold"] == pytest.approx(0.05 / 6)
    assert rq2["ranking"]["bpe"] == [16000, 32000, 8000]
    assert rq2["consistent"] is (rq2["ranking"]["bpe"] == rq2["ranking"]["unigram"])
    rq3 = questions["rq3"]
    assert rq3["test"]["n"] == 6
    assert -1 <= rq3["test"]["rho"] < 0 and 0 <= rq3["test"]["p"] <= 1
    assert rq3["valid"]["rho"] < 0


def test_the_teacher_is_the_best_seed_of_the_best_mean(
    data: Path, runs: list[dict], replicas: list[dict]
) -> None:
    teacher = select_teacher(runs + replicas, ["bpe_16000", "unigram_16000"])

    candidates = [r for r in runs + replicas if r["tokenizer_name"] == "bpe_16000"]
    best = max(candidates, key=lambda r: r["valid"]["metrics"]["chrf"]["score"])
    assert teacher["configuration"] == "bpe_16000"
    assert teacher["run"] == best["name"]
    assert set(teacher["valid_chrf_means"]) == {"bpe_16000", "unigram_16000"}


@pytest.mark.parametrize(
    ("words", "label"), [(1, "1-10"), (10, "1-10"), (11, "11-20"), (40, "31-40"), (41, "41+")]
)
def test_length_buckets_have_inclusive_edges(words: int, label: str) -> None:
    assert bucket_label(words) == label


def test_every_sentence_falls_into_one_bucket(runs: list[dict]) -> None:
    rows = length_buckets(runs[1], "test")

    assert [row["bucket"] for row in rows] == ["1-10", "11-20", "21-30", "31-40", "41+"]
    assert sum(row["sentences"] for row in rows) == 120
    assert all(0 <= row["chrf"] <= 100 for row in rows)


def test_the_analysis_is_written_from_its_numbers(
    tmp_path: Path, runs: list[dict], replicas: list[dict]
) -> None:
    reference = {
        "name": "ref-system",
        "model_id": "org/model",
        "revision": "abc",
        "license": "cc-by-4.0",
        "test": runs[0]["test"],
        "valid": runs[0]["valid"],
    }

    result = analyse(runs, replicas, [reference])
    text = markdown_analysis(result)

    json.dumps(result)
    assert result["top_two"] == ["bpe_16000", "unigram_16000"]
    assert result["seeds"][0]["seeds"] == 3
    assert result["seed_noise"] > 0
    assert result["top_two_comparison"]["test"]["a"].startswith("bpe_16000")
    assert [row["system"] for row in result["length_buckets"]][:1] == [result["teacher"]["run"]]
    assert {row["system"] for row in result["length_buckets"]} >= {"ref-system"}
    for heading in ("RQ1", "RQ2", "RQ3", "Teacher", "Reference systems", "source length"):
        assert heading in text
    assert "no difference detected" in text
    # Descriptive additions: the loss minimum of each seed-1 run and the validation order.
    assert [row["tokenizer"] for row in result["loss_minima"]][:2] == ["bpe_8000", "bpe_16000"]
    assert result["loss_minima"][0] == {
        "tokenizer": "bpe_8000",
        "update": 2000,
        "nll": pytest.approx(2.08),
        "final_update": 3000,
        "final_nll": 2.5,
    }
    ranking = result["research_questions"]["rq2"]["ranking_valid"]
    assert sorted(ranking["bpe"]) == list(SIZES)
    assert "Validation loss" in text and "On validation" in text
    assert "on test and" in text and "on validation." in text
    assert "## chrF++ and BLEU" in text
    assert "BLEU shows the same direction" in text or "No difference is supported" in text
    assert "cc-by-4.0" in text
    assert "None" not in text and "nan" not in text.split()


def test_sampled_sentences_are_repeatable_and_complete(runs: list[dict]) -> None:
    samples = sample_sentences(runs[0], "valid", 5, seed=0)

    assert samples == sample_sentences(runs[0], "valid", 5, seed=0)
    assert samples != sample_sentences(runs[0], "valid", 5, seed=1)
    numbers = [sample["line"] for sample in samples]
    assert numbers == sorted(set(numbers)) and len(numbers) == 5
    hypotheses = Path(runs[0]["valid"]["hypotheses"]).read_text().splitlines()
    for sample in samples:
        assert sample["hypothesis"] == hypotheses[sample["line"] - 1]
        assert sample["source"] and sample["reference"]


def test_no_more_sentences_can_be_sampled_than_exist(runs: list[dict]) -> None:
    assert len(sample_sentences(runs[0], "valid", 500, seed=0)) == 120


def test_the_analysis_needs_replicated_runs(runs: list[dict]) -> None:
    with pytest.raises(ValueError, match="seeds"):
        analyse(runs, [], [])


def dropout_run(data: Path, dropout: float, quality: float, losses: list[float]) -> dict:
    result = run(data, "bpe", 16000, seed=int(dropout * 100), quality=quality)
    curve = [{"update": 1000 * (i + 1), "nll": loss} for i, loss in enumerate(losses)]
    return result | {"dropout": dropout, "updates": 1000 * len(losses), "curve": {"valid": curve}}


def test_dropout_is_chosen_by_validation_and_the_budget_by_its_loss_curve(data: Path) -> None:
    # The chosen run stops improving; the other one is still improving fast.
    flat = dropout_run(data, 0.1, 0.8, [5, 3, 2.5, 2.6, 2.7, 2.7, 2.6, 2.55])
    slow = dropout_run(data, 0.3, 0.6, [6, 4, 3.5, 3.2, 3.0, 2.8, 2.6, 2.4])

    choice = select_dropout([slow, flat], window=2000, min_improvement=0.01)

    assert choice["chosen_dropout"] == 0.1 and choice["chosen_run"] == flat["name"]
    assert choice["extend_budget"] is False
    first, second = choice["candidates"]
    assert (first["dropout"], second["dropout"]) == (0.1, 0.3)
    assert first["relative_improvement"] == pytest.approx((2.5 - 2.55) / 2.5)
    assert second["relative_improvement"] == pytest.approx((2.8 - 2.4) / 2.8)


def test_the_budget_is_extended_when_the_chosen_run_still_improves(data: Path) -> None:
    improving = dropout_run(data, 0.3, 0.9, [5, 4, 3, 2.5])
    other = dropout_run(data, 0.1, 0.5, [5, 3, 2.5, 2.6])

    choice = select_dropout([improving, other], window=1000, min_improvement=0.01)

    assert choice["chosen_dropout"] == 0.3 and choice["extend_budget"] is True


def test_dropout_candidates_must_share_their_budget(data: Path) -> None:
    a = dropout_run(data, 0.1, 0.5, [3, 2, 1])
    b = dropout_run(data, 0.3, 0.5, [3, 2])

    with pytest.raises(ValueError, match="updates"):
        select_dropout([a, b], window=1000, min_improvement=0.01)
