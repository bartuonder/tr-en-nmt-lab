"""The serving modes: how each is started and how requests are put to it."""

import json
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Mode:
    # Compose service and profile.
    service: str
    environment: dict[str, str]
    port: int
    path: str
    metrics_port: int


FASTAPI = ("/translate", 8000)
MODES = {
    "fastapi-none": Mode("fastapi", {"NMT_BATCHING": "none"}, 8000, FASTAPI[0], 8000),
    "fastapi-micro": Mode("fastapi", {"NMT_BATCHING": "micro"}, 8000, FASTAPI[0], 8000),
    "triton": Mode("triton", {}, 8100, "/v2/models/translator/infer", 8002),
}


def request_body(service: str, sentences: Sequence[str]) -> dict[str, Any]:
    if service == "fastapi":
        return {"sentences": list(sentences)}
    tensor = {
        "name": "text",
        "shape": [len(sentences), 1],
        "datatype": "BYTES",
        "data": list(sentences),
    }
    return {"inputs": [tensor]}


def translations(service: str, payload: dict[str, Any]) -> list[str]:
    if service == "fastapi":
        return payload["translations"]
    (output,) = payload["outputs"]
    return output["data"]


def post(url: str, body: dict[str, Any], timeout: float = 120) -> dict[str, Any]:
    request = urllib.request.Request(
        url, json.dumps(body).encode("utf-8"), {"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


def batch_counters(service: str, metrics: str) -> tuple[float, float]:
    """Sentences translated and batches run so far, from a Prometheus metrics page."""
    names = {
        "fastapi": ("nmt_batch_size_sum", "nmt_batch_size_count"),
        "triton": ("nv_inference_count", "nv_inference_exec_count"),
    }[service]
    totals = [0.0, 0.0]
    for line in metrics.splitlines():
        for index, name in enumerate(names):
            if line.startswith((f"{name} ", f"{name}{{")):
                totals[index] += float(line.rsplit(" ", 1)[1])
    return totals[0], totals[1]
