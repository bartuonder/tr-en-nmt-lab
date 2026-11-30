import importlib.util
import sys
import tomllib
import types
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

from fastapi_app.app import MAX_REQUEST_SENTENCES, Settings
from nmt.serving import Translator

ROOT = Path(__file__).parents[1]
MODEL_DIR = ROOT / "serving" / "triton_repo" / "translator"
LINES = ["hükümet açıklama yaptı", "çok güzel bir şehir .", "üç gün", "ekonomi büyüme dedi ."]


@dataclass
class FakeTensor:
    name: str
    values: np.ndarray

    def as_numpy(self) -> np.ndarray:
        return self.values


@dataclass
class FakeResponse:
    output_tensors: list
    error: object = None


class FakeError(str):
    INVALID_ARG = 3

    def __new__(cls, message: str, code: int) -> "FakeError":
        error = super().__new__(cls, message)
        error.code = code
        return error


def fake_utils() -> types.ModuleType:
    """The parts of the server's helper module that the model uses."""
    module = types.ModuleType("triton_python_backend_utils")
    module.Tensor = FakeTensor
    module.InferenceResponse = FakeResponse
    module.TritonError = FakeError
    module.Logger = types.SimpleNamespace(log_info=lambda message: None)
    module.get_input_tensor_by_name = lambda request, name: request[name]
    return module


def request_for(lines: list[bytes]) -> dict:
    values = np.array([[line] for line in lines], dtype=np.object_)
    return {"text": FakeTensor("text", values)}


def encoded(lines: list[str]) -> dict:
    return request_for([line.encode() for line in lines])


@pytest.fixture
def model(monkeypatch: pytest.MonkeyPatch, bundle: Path):
    monkeypatch.setitem(sys.modules, "triton_python_backend_utils", fake_utils())
    monkeypatch.setenv("NMT_BUNDLE", str(bundle))
    monkeypatch.setenv("NMT_DEVICE", "cpu")
    spec = importlib.util.spec_from_file_location("triton_model", MODEL_DIR / "1" / "model.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    instance = module.TritonPythonModel()
    instance.initialize({})
    return instance


def texts(response: FakeResponse) -> list[str]:
    (output,) = response.output_tensors
    assert output.name == "translation" and output.values.shape[1:] == (1,)
    return [row[0].decode() for row in output.values]


def test_requests_are_translated_in_one_batch_and_answered_separately(
    model, bundle: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    batches = []
    translate = model.translator.translate
    monkeypatch.setattr(
        model.translator, "translate", lambda lines: batches.append(list(lines)) or translate(lines)
    )

    responses = model.execute([encoded(LINES[:1]), encoded(LINES[1:])])

    assert batches == [LINES]
    expected = Translator(bundle, "cpu").translate(LINES)
    assert [texts(r) for r in responses] == [expected[:1], expected[1:]]


def test_a_bad_request_fails_alone(model, bundle: Path) -> None:
    requests = [encoded(["üç gün", " "]), encoded(LINES[:2]), request_for([b"\xff\xfe"])]

    bad, good, broken = model.execute(requests)

    assert bad.error == "sentence 1: empty sentence" and bad.output_tensors == []
    assert bad.error.code == broken.error.code == FakeError.INVALID_ARG
    assert broken.error == "input is not valid UTF-8"
    assert good.error is None
    assert texts(good) == Translator(bundle, "cpu").translate(LINES[:2])


def test_only_bad_requests_translate_nothing(model) -> None:
    (response,) = model.execute([encoded([""])])

    assert "empty sentence" in response.error


def test_the_batching_limits_match_the_fastapi_defaults() -> None:
    config = (MODEL_DIR / "config.pbtxt").read_text()

    assert f"max_batch_size: {Settings().max_batch}\n" in config
    assert Settings().max_batch == MAX_REQUEST_SENTENCES
    delay = int(Settings().max_wait_ms * 1000)
    assert f"max_queue_delay_microseconds: {delay}\n" in config


def test_container_packages_are_the_locked_versions() -> None:
    lock = tomllib.loads((ROOT / "uv.lock").read_text())
    locked = {}
    for package in lock["package"]:
        locked.setdefault(package["name"], set()).add(package["version"])
    lines = (ROOT / "serving" / "triton_repo" / "requirements.txt").read_text().splitlines()
    pins = dict(line.split("==") for line in lines if line and not line.startswith("#"))

    assert set(pins) == {"ctranslate2", "nvidia-cublas-cu12", "sentencepiece"}
    for name, version in pins.items():
        assert version in locked[name], name
