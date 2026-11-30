# Serving

Two servers translate with the same CTranslate2 bundle:

| Mode | Server | Batching |
|---|---|---|
| `fastapi-none` | FastAPI | every request is translated on its own |
| `fastapi-micro` | FastAPI | waiting requests are combined (default) |
| `triton` | Triton Inference Server, Python backend | Triton dynamic batching |

Both batching modes combine at most 32 sentences and wait at most 5 ms. Measurements are in
`docs/serving.md`.

## Requirements

- Linux (or WSL2) with an NVIDIA GPU, `uv` and `make`.
- Docker with Compose and GPU access: `docker run --rm --gpus all ubuntu nvidia-smi` must list
  the GPU.
- Disk space: the Triton image takes tens of gigabytes. Check the free space of the disk that
  holds Docker's data (on WSL2, the Windows drive, which `df` inside Linux does not show)
  before the first build.

All commands run from the repository root. Set up the Python environment once:

    make setup

## 1. Build a bundle

A bundle is a directory with the exported model, the tokenizer and the decoding settings.

**With the trained models** (after the training, evaluation and distillation steps, which leave
checkpoints under `runs/`):

    uv run python scripts/export_models.py --config configs/benchmark.yaml
    uv run python scripts/make_serving_bundle.py

This writes `runs/serving/student` (6+2 distilled student, the default) and
`runs/serving/teacher`, both in `int8_float16`. `configs/serving.yaml` names the models and the
compute type.

**Without the translation data**, to try the servers from a fresh checkout: train the small
model of the smoke test and bundle it. It translates synthetic words only.

    make smoke
    uv run python scripts/make_demo_bundle.py --run "$(ls -d runs/smoke-* | tail -1)"
    export NMT_BUNDLES="$PWD/runs/serving-demo"

## 2. Start a server

One server at a time uses the GPU. The first start builds the image.

    docker compose -f serving/compose.yaml --profile fastapi up --build --wait
    docker compose -f serving/compose.yaml --profile fastapi down

    docker compose -f serving/compose.yaml --profile triton up --build --wait
    docker compose -f serving/compose.yaml --profile triton down

Settings are environment variables:

| Variable | Default | Meaning |
|---|---|---|
| `NMT_MODEL` | `student` | bundle to serve: `student` or `teacher` |
| `NMT_BUNDLES` | `runs/serving` | directory that holds the bundles (use an absolute path) |
| `NMT_BATCHING` | `micro` | FastAPI only: `micro` or `none` |
| `NMT_MAX_BATCH` | `32` | FastAPI only: sentences per batch |
| `NMT_MAX_WAIT_MS` | `5` | FastAPI only: longest wait for further requests |

The Triton limits are in `triton_repo/translator/config.pbtxt`.

## 3. Send requests

FastAPI, port 8000 (at most 32 sentences per request):

    curl -s http://127.0.0.1:8000/healthz
    curl -s http://127.0.0.1:8000/translate -H 'Content-Type: application/json' \
        -d '{"sentences": ["Merhaba dünya."]}'

Triton, port 8100:

    curl -s http://127.0.0.1:8100/v2/models/translator/infer -H 'Content-Type: application/json' \
        -d '{"inputs": [{"name": "text", "shape": [1, 1], "datatype": "BYTES",
             "data": ["Merhaba dünya."]}]}'

Empty sentences and sentences longer than the model accepts are refused with an error.

## 4. Metrics

FastAPI serves Prometheus metrics at `/metrics` (requests, latency, batch size); Triton serves
its own at port 8002. To scrape them, add the monitoring profile:

    docker compose -f serving/compose.yaml --profile fastapi --profile monitoring up --wait
    docker compose -f serving/compose.yaml --profile fastapi --profile monitoring down

Prometheus is then at <http://127.0.0.1:9090>.

## 5. Identity check and load test

    PYTHONPATH=serving uv run python -m loadtest.identity
    PYTHONPATH=serving uv run --group loadtest python -m loadtest.run
    PYTHONPATH=serving uv run python -m loadtest.report

Build both images first (section 2). The identity check sends the same sentences to the three
modes and compares the answers with an offline translation. The load test starts a fresh server
for every model, mode and repeat and keeps finished results, so an interrupted run continues
where it stopped.

With the demo bundle, give all three commands its sentences and keep the output out of
`results/`:

    demo="$(ls -d runs/smoke-* | tail -1)/data/test.tr"
    PYTHONPATH=serving uv run python -m loadtest.identity --bundles "$NMT_BUNDLES" \
        --models student --source "$demo" --out runs/loadtest/demo/identity.json
    PYTHONPATH=serving uv run --group loadtest python -m loadtest.run --bundles "$NMT_BUNDLES" \
        --models student --sentences "$demo" --work runs/loadtest/demo/work \
        --out runs/loadtest/demo/load
    PYTHONPATH=serving uv run python -m loadtest.report --load runs/loadtest/demo/load \
        --identity runs/loadtest/demo/identity.json --csv runs/loadtest/demo/load.csv \
        --markdown runs/loadtest/demo/serving.md

The full load test takes well over an hour; `--repeats`, `--concurrency` and `--duration`
shorten it (give `loadtest.report` the same `--repeats`).

## Choices and limits

- Triton: `tritonserver:26.10-py3` (Triton 2.74.0), pinned by digest in
  `triton_repo/Dockerfile`. CTranslate2 needs cuBLAS for CUDA 12, which the image does not
  contain, so the CUDA 12 package of `uv.lock` is installed next to it.
- The Python backend runs one translator instance on the GPU.
- Ports are bound to `127.0.0.1`. There is no authentication or TLS; put a proxy in front
  before exposing a server.
- The optional gateway between FastAPI and Triton and a Grafana dashboard are not included.
- With `int8_float16`, the translation of a sentence can depend on the other sentences of its
  batch; see the identity check in `docs/serving.md`.
