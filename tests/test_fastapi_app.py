from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from fastapi_app.app import MAX_REQUEST_SENTENCES, Settings, create_app
from nmt.serving import Translator

LINES = ["hükümet açıklama yaptı", "çok güzel bir şehir .", "üç gün"]


@pytest.fixture(params=["micro", "none"])
def client(request: pytest.FixtureRequest, bundle: Path) -> Iterator[TestClient]:
    settings = Settings(bundle=bundle, device="cpu", batching=request.param)
    with TestClient(create_app(settings)) as client:
        yield client


def test_translations_match_the_bundle(client: TestClient, bundle: Path) -> None:
    response = client.post("/translate", json={"sentences": LINES})

    assert response.status_code == 200
    translator = Translator(bundle, "cpu")
    assert response.json() == {"translations": translator.translate(LINES), "model": "tiny"}


def test_health_names_the_model_and_how_it_runs(client: TestClient) -> None:
    health = client.get("/healthz").json()

    assert health["status"] == "ok" and health["model"] == "tiny"
    assert health["device"] == "cpu" and health["compute_type"] == "float32"
    assert health["batching"] in ("micro", "none")


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"sentences": []},
        {"sentences": "not a list"},
        {"sentences": ["ok", " "]},
        {"sentences": ["gün " * 80]},
        {"sentences": ["a"] * (MAX_REQUEST_SENTENCES + 1)},
    ],
)
def test_bad_requests_are_refused(client: TestClient, body: dict) -> None:
    assert client.post("/translate", json=body).status_code == 422


def test_metrics_count_requests_sentences_and_batches(client: TestClient) -> None:
    client.post("/translate", json={"sentences": LINES})
    client.post("/translate", json={"sentences": []})
    client.get("/healthz")

    text = client.get("/metrics").text

    assert 'nmt_requests_total{status="200"} 1.0' in text
    assert 'nmt_requests_total{status="422"} 1.0' in text
    assert "nmt_sentences_total 3.0" in text
    assert "nmt_request_latency_seconds_count 2.0" in text
    assert "nmt_batch_size_count 1.0" in text and "nmt_batch_size_sum 3.0" in text


def test_settings_come_from_the_environment() -> None:
    env = {
        "NMT_BUNDLE": "/models/teacher",
        "NMT_DEVICE": "cuda",
        "NMT_BATCHING": "none",
        "NMT_MAX_BATCH": "8",
        "NMT_MAX_WAIT_MS": "2.5",
    }

    settings = Settings.from_env(env)

    assert settings == Settings(Path("/models/teacher"), "cuda", "none", 8, 2.5)
    assert Settings.from_env({}) == Settings()
    assert Settings().bundle.name == "student" and Settings().batching == "micro"


def test_an_unknown_batching_mode_is_refused() -> None:
    with pytest.raises(ValueError, match="NMT_BATCHING"):
        Settings.from_env({"NMT_BATCHING": "dynamic"})
