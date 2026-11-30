"""HTTP service around a serving bundle: /translate, /healthz and Prometheus /metrics.

Settings come from the environment; see ``serving/README.md``.
"""

import logging
import os
import time
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Request, Response
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Histogram,
    generate_latest,
)
from pydantic import BaseModel, Field

from fastapi_app.batching import MicroBatcher
from nmt.serving import Translator

# Also the largest batch of the Triton model, so that both servers accept the same requests.
MAX_REQUEST_SENTENCES = 32
BATCH_BUCKETS = (1, 2, 4, 8, 16, 32)
LATENCY_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0)

logger = logging.getLogger("uvicorn.error")


@dataclass(frozen=True)
class Settings:
    bundle: Path = Path("runs/serving/student")
    device: str = "auto"
    batching: Literal["micro", "none"] = "micro"
    max_batch: int = 32
    max_wait_ms: float = 5.0

    @classmethod
    def from_env(cls, env: Mapping[str, str] = os.environ) -> "Settings":
        batching = env.get("NMT_BATCHING", cls.batching)
        if batching not in ("micro", "none"):
            raise ValueError(f"NMT_BATCHING must be micro or none, not {batching!r}")
        return cls(
            bundle=Path(env.get("NMT_BUNDLE", str(cls.bundle))),
            device=env.get("NMT_DEVICE", cls.device),
            batching=batching,
            max_batch=int(env.get("NMT_MAX_BATCH", cls.max_batch)),
            max_wait_ms=float(env.get("NMT_MAX_WAIT_MS", cls.max_wait_ms)),
        )


class TranslateRequest(BaseModel):
    sentences: list[str] = Field(min_length=1, max_length=MAX_REQUEST_SENTENCES)


class TranslateResponse(BaseModel):
    translations: list[str]
    model: str


class Metrics:
    def __init__(self) -> None:
        # A registry per application, so that several can exist in one process.
        self.registry = CollectorRegistry()
        self.requests = Counter(
            "nmt_requests", "Translation requests", ["status"], registry=self.registry
        )
        self.sentences = Counter("nmt_sentences", "Sentences translated", registry=self.registry)
        self.latency = Histogram(
            "nmt_request_latency_seconds",
            "Time to answer a translation request",
            buckets=LATENCY_BUCKETS,
            registry=self.registry,
        )
        self.batch_size = Histogram(
            "nmt_batch_size",
            "Sentences translated together",
            buckets=BATCH_BUCKETS,
            registry=self.registry,
        )


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    metrics = Metrics()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        translator = Translator(settings.bundle, settings.device)
        # The first call allocates memory on the device; no client should wait for it.
        translator.translate(["Merhaba."])
        batcher = MicroBatcher(
            translator.translate,
            max_batch=settings.max_batch,
            max_wait_ms=settings.max_wait_ms,
            merge=settings.batching == "micro",
            on_batch=metrics.batch_size.observe,
        )
        batcher.start()
        app.state.translator, app.state.batcher = translator, batcher
        logger.info(
            "serving %s on %s (%s), batching %s",
            translator.info.model,
            translator.device,
            translator.compute_type,
            settings.batching,
        )
        try:
            yield
        finally:
            await batcher.stop()

    app = FastAPI(title="Turkish to English translation", lifespan=lifespan)

    @app.middleware("http")
    async def measure(request: Request, call_next):
        if request.url.path != "/translate":
            return await call_next(request)
        start = time.perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            return response
        finally:
            metrics.requests.labels(str(status)).inc()
            metrics.latency.observe(time.perf_counter() - start)

    @app.post("/translate")
    async def translate(body: TranslateRequest) -> TranslateResponse:
        translator: Translator = app.state.translator
        for number, sentence in enumerate(body.sentences):
            if problem := translator.problem(sentence):
                raise HTTPException(422, f"sentence {number}: {problem}")
        translations = await app.state.batcher.submit(body.sentences)
        metrics.sentences.inc(len(translations))
        return TranslateResponse(translations=translations, model=translator.info.model)

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        translator: Translator = app.state.translator
        return {
            "status": "ok",
            "model": translator.info.model,
            "device": translator.device,
            "compute_type": translator.compute_type,
            "batching": settings.batching,
        }

    @app.get("/metrics")
    async def prometheus_metrics() -> Response:
        return Response(generate_latest(metrics.registry), media_type=CONTENT_TYPE_LATEST)

    return app
