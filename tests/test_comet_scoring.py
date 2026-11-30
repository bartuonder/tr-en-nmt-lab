import importlib.util
import json
import tomllib
import types
from pathlib import Path

import pytest

from nmt.files import write_json

ROOT = Path(__file__).parents[1]


@pytest.fixture(scope="module")
def script() -> types.ModuleType:
    path = ROOT / "metrics" / "score_comet.py"
    spec = importlib.util.spec_from_file_location("score_comet", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_script_scores_the_systems_of_the_results(
    script: types.ModuleType, tmp_path: Path
) -> None:
    for folder, name in (("runs", "teacher"), ("students", "kd"), ("references", "other")):
        write_json(tmp_path / folder / f"{name}.json", {"name": name, "test": {}})
    write_json(tmp_path / "teacher.json", {"teacher": "teacher"})

    names = [system["system"] for system in script.stored_systems(tmp_path)]

    assert names == ["teacher", "kd", "other"]


def test_the_script_refuses_a_file_that_differs(script: types.ModuleType, tmp_path: Path) -> None:
    path = tmp_path / "x"
    path.write_text("a")

    with pytest.raises(ValueError, match="not the file"):
        script.verified(str(path), "0" * 64)


def test_loading_points_the_model_at_the_local_encoder(
    script: types.ModuleType, tmp_path: Path
) -> None:
    model = tmp_path / "model"
    (model / "checkpoints").mkdir(parents=True)
    (model / "checkpoints" / "model.ckpt").write_bytes(b"weights")
    original = "dropout: 0.1\npretrained_model: xlm-roberta-large\n"
    (model / "hparams.yaml").write_text(original)

    checkpoint = script.loading_directory(model, tmp_path / "encoder", tmp_path / "load")
    again = script.loading_directory(model, tmp_path / "encoder", tmp_path / "load")

    assert checkpoint == again and checkpoint.read_bytes() == b"weights"
    text = (tmp_path / "load" / "hparams.yaml").read_text()
    assert f"pretrained_model: {(tmp_path / 'encoder').resolve()}\n" in text
    assert (model / "hparams.yaml").read_text() == original


def test_the_segment_file_keeps_one_column_per_system(
    script: types.ModuleType, tmp_path: Path
) -> None:
    script.write_segments(tmp_path / "s.csv", {"a": [0.1, 0.2], "b": [0.3, 0.4]})

    assert (tmp_path / "s.csv").read_text().splitlines() == [
        "a,b",
        "0.100000,0.300000",
        "0.200000,0.400000",
    ]


def test_the_metric_environment_is_separate_and_pinned() -> None:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())
    groups = [*project["dependency-groups"].values(), project["project"]["dependencies"]]
    assert not any("comet" in requirement for group in groups for requirement in group)
    lock = tomllib.loads((ROOT / "metrics" / "uv.lock").read_text())
    versions = {package["name"]: package["version"] for package in lock["package"]}
    assert versions["unbabel-comet"] == "2.2.7"
    # The compromised releases.
    assert versions["pytorch-lightning"] not in ("2.6.2", "2.6.3")
    assert "lightning" not in versions or versions["lightning"] not in ("2.6.2", "2.6.3")


def test_the_data_notes_record_the_pinned_files(script: types.ModuleType) -> None:
    notes = (ROOT / "data" / "README.md").read_text()

    for repository, revision, _ in (script.MODEL, script.ENCODER):
        assert repository in notes and revision in notes
    assert script.MODEL[2]["checkpoints/model.ckpt"] in notes


def test_the_recorded_scores_use_the_pinned_model(script: types.ModuleType) -> None:
    path = ROOT / "results" / "comet" / "scores.json"
    if not path.exists():
        pytest.skip("not scored yet")
    record = json.loads(path.read_text())

    assert record["model"]["revision"] == script.MODEL[1]
    assert record["model"]["files"] == script.MODEL[2]
    assert record["encoder"]["revision"] == script.ENCODER[1]
