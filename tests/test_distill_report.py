import json
import random
from pathlib import Path

import pytest

from nmt.distill_report import markdown_students, summarize_students, write_student_csv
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
SIZES = {"3x3-d256": (3, 3, 256), "6x2-d512": (6, 2, 512)}


@pytest.fixture(scope="module")
def data(tmp_path_factory: pytest.TempPathFactory) -> Path:
    directory = tmp_path_factory.mktemp("students")
    rng = random.Random(0)
    write_lines(directory / "ref.en", [" ".join(rng.choices(WORDS, k=8)) for _ in range(150)])
    return directory


def result(data: Path, name: str, quality: float, layers: tuple, parameters: int) -> dict:
    rng = random.Random(name)
    references = (data / "ref.en").read_text().splitlines()
    splits = {}
    for split in ("valid", "test"):
        hypotheses = [
            line if rng.random() < quality else " ".join(rng.choices(WORDS, k=8))
            for line in references
        ]
        output = data / f"{name}.{split}.hyp"
        write_lines(output, hypotheses)
        splits[split] = {
            "reference": str(data / "ref.en"),
            "reference_sha256": sha256_file(data / "ref.en"),
            "metrics": score(hypotheses, references),
            "hypotheses": str(output),
            "hypotheses_sha256": sha256_file(output),
        }
    encoder, decoder, dim = layers
    model = {
        "encoder_layers": encoder,
        "decoder_layers": decoder,
        "d_model": dim,
        "ffn_dim": 2 * dim,
    }
    return {
        "name": name,
        "tokenizer_sha256": "same",
        "parameters": parameters,
        "epochs": 30.0,
        "selection": {"length_penalty": 1.6},
        "training": {
            "config": {"model": model, "train_target": "data/distill/teacher/train.en"},
            "train_seconds": 1800.0,
        },
        **splits,
    }


@pytest.fixture(scope="module")
def students(data: Path) -> tuple[dict, list[dict]]:
    teacher = result(data, "unigram_8000-d0.1-s1", 0.9, (6, 6, 512), 35_000_000)
    runs = []
    for size, (encoder, decoder, dim) in SIZES.items():
        runs.append(result(data, f"kd-{size}-unigram", 0.7, (encoder, decoder, dim), 10_000_000))
        runs.append(result(data, f"real-{size}-unigram", 0.3, (encoder, decoder, dim), 10_000_000))
    return teacher, runs


def test_students_are_compared_with_their_controls_and_the_teacher(
    students: tuple[dict, list[dict]],
) -> None:
    teacher, runs = students

    summary = summarize_students(teacher, runs)

    assert [row["system"] for row in summary["systems"]] == [
        "unigram_8000-d0.1-s1",
        "kd-3x3-d256-unigram",
        "real-3x3-d256-unigram",
        "kd-6x2-d512-unigram",
        "real-6x2-d512-unigram",
    ]
    first = summary["systems"][1]
    assert (first["data"], first["layers"], first["d_model"]) == ("distilled", "3+3", 256)
    assert summary["systems"][2]["data"] == "real"
    teacher_chrf = teacher["test"]["metrics"]["chrf"]["score"]
    assert first["test_chrf_minus_teacher"] == pytest.approx(
        runs[0]["test"]["metrics"]["chrf"]["score"] - teacher_chrf
    )
    effect = summary["distilled_against_real"]
    assert [row["student"] for row in effect] == ["3x3-d256", "6x2-d512"]
    assert effect[0]["chrf_delta"] > 0 and effect[0]["chrf_p"] < 0.01
    against = summary["distilled_against_teacher"]
    assert [row["student"] for row in against] == ["3x3-d256", "6x2-d512"]
    assert against[0]["chrf_delta"] < 0


def test_a_student_with_another_tokenizer_is_refused(students: tuple[dict, list[dict]]) -> None:
    teacher, runs = students

    with pytest.raises(ValueError, match="tokenizer"):
        summarize_students(teacher, [runs[0] | {"tokenizer_sha256": "other"}, *runs[1:]])


def test_report_files_are_written_from_the_summary(
    tmp_path: Path, students: tuple[dict, list[dict]]
) -> None:
    summary = summarize_students(*students)

    text = markdown_students(summary)
    write_student_csv(tmp_path / "students.csv", summary)

    json.dumps(summary)
    assert "Distilled against real data" in text and "3x3-d256" in text
    assert "35.0" in text and "None" not in text
    lines = (tmp_path / "students.csv").read_text().splitlines()
    assert len(lines) == 6 and lines[0].startswith("system,")
