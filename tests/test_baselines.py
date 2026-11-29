import json
from pathlib import Path

import pytest

from nmt.baselines import REFERENCES, Reference, evaluate_reference
from nmt.files import read_lines, write_lines
from nmt.study_eval import EvaluationPlan

FAKE = Reference("fake-system", "org/model", "0" * 40, "1" * 64, "mit")


@pytest.fixture
def plan(tmp_path: Path) -> EvaluationPlan:
    for split in ("valid", "test"):
        write_lines(tmp_path / f"{split}.tr", [f"{split} bir", f"{split} iki"])
        write_lines(tmp_path / f"{split}.en", [f"{split} one", f"{split} two"])
    return EvaluationPlan(
        valid_source=str(tmp_path / "valid.tr"),
        valid_reference=str(tmp_path / "valid.en"),
        test_source=str(tmp_path / "test.tr"),
        test_reference=str(tmp_path / "test.en"),
    )


def test_both_reference_systems_are_pinned() -> None:
    assert [r.name for r in REFERENCES] == ["opus-mt-tr-en", "nllb-200-distilled-600M"]
    for reference in REFERENCES:
        assert len(reference.revision) == 40
        assert len(reference.weights_sha256) == 64
        assert reference.license
    assert REFERENCES[1].source_language == "tur_Latn"
    assert REFERENCES[1].target_language == "eng_Latn"


def test_a_reference_is_scored_like_a_study_run(tmp_path: Path, plan: EvaluationPlan) -> None:
    seen = []

    def translate(lines: list[str]) -> list[str]:
        seen.append(lines)
        return [line.replace("bir", "one").replace("iki", "two") for line in lines]

    result = evaluate_reference(
        FAKE, lambda: translate, plan, tmp_path / "runs", tmp_path / "results"
    )

    assert [lines[0] for lines in seen] == ["valid bir", "test bir"]
    stored = json.loads((tmp_path / "results" / "fake-system.json").read_text())
    assert stored == result
    assert result["model_id"] == "org/model" and result["license"] == "mit"
    for split in ("valid", "test"):
        assert result[split]["metrics"]["bleu"]["signature"]
        assert read_lines(Path(result[split]["hypotheses"])) == [f"{split} one", f"{split} two"]
    assert result["decode"]["beam_size"] == 5


def test_a_scored_reference_is_not_translated_again(tmp_path: Path, plan: EvaluationPlan) -> None:
    def loaded() -> object:
        return lambda lines: lines

    first = evaluate_reference(FAKE, loaded, plan, tmp_path / "runs", tmp_path / "results")

    def never() -> object:
        raise AssertionError("the model must not be loaded again")

    second = evaluate_reference(FAKE, never, plan, tmp_path / "runs", tmp_path / "results")

    assert second == first
