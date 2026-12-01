# gpu: CUDA build of torch. cpu: CPU-only build, used in CI.
TORCH_GROUP ?= gpu
UV_FLAGS := --locked --no-default-groups --group dev --group serve --group $(TORCH_GROUP)
RUN := uv run $(UV_FLAGS)
PY := $(RUN) python
SERVING := PYTHONPATH=serving $(RUN) --group loadtest python
COMPOSE := docker compose -f serving/compose.yaml
SERVER ?= fastapi

.PHONY: setup lint test smoke
.PHONY: data tokenizers iwslt14 train ablation eval teacher distill export benchmark
.PHONY: bundle serve serve-down loadtest report environment comet averaging

setup:
	uv sync $(UV_FLAGS)

lint:
	$(RUN) ruff check .
	$(RUN) ruff format --check .

test:
	$(RUN) pytest

smoke:
	$(PY) scripts/smoke.py

# The pipeline, in this order. The README says what each step needs and how long it takes.
data:
	$(PY) scripts/prepare_data.py --config configs/data.yaml

tokenizers:
	$(PY) scripts/train_tokenizers.py --config configs/tokenizer.yaml

# Pipeline check on IWSLT14 German-English.
iwslt14:
	$(PY) scripts/prepare_iwslt14.py
	$(PY) scripts/run_ablation.py --config configs/studies/iwslt14.yaml

# A single run of configs/train.yaml, e.g. make train ARGS="--set updates=1000".
train:
	$(PY) -m nmt.train --config configs/train.yaml $(ARGS)

ablation:
	$(PY) scripts/run_ablation.py --config configs/studies/dropout.yaml
	$(PY) scripts/analyze.py --dropout configs/studies/dropout.yaml
	$(PY) scripts/run_ablation.py --config configs/studies/ablation.yaml
	$(PY) scripts/run_ablation.py --config configs/studies/seeds.yaml

eval:
	$(RUN) --group baselines python scripts/run_baselines.py
	$(PY) scripts/analyze.py

teacher:
	$(PY) scripts/run_ablation.py --config configs/studies/teacher.yaml
	$(PY) scripts/teacher_check.py

distill:
	$(PY) scripts/run_distill.py --config configs/distill.yaml
	$(PY) scripts/run_ablation.py --config configs/studies/students.yaml

export:
	$(PY) scripts/export_models.py --config configs/benchmark.yaml
	$(PY) scripts/check_export.py --config configs/benchmark.yaml

benchmark:
	$(PY) scripts/benchmark.py --config configs/benchmark.yaml

bundle:
	$(PY) scripts/make_serving_bundle.py

# make serve SERVER=triton
serve:
	$(COMPOSE) --profile $(SERVER) up --build --wait

serve-down:
	$(COMPOSE) --profile $(SERVER) down

# Needs both service images (make serve builds them) and a free GPU.
loadtest:
	$(COMPOSE) --profile fastapi --profile triton build
	$(PY) scripts/make_serving_bundle.py --set compute_type=float32 \
		bundles_dir=runs/serving-float32 --models student
	$(SERVING) -m loadtest.identity --bundles runs/serving runs/serving-float32
	$(SERVING) -m loadtest.run

# Checkpoint averaging on a repeat of the teacher run (docs/averaging_plan.md).
averaging:
	$(PY) scripts/run_ablation.py --config configs/studies/averaging.yaml
	$(PY) scripts/average_checkpoints.py

# COMET runs in its own environment (metrics/) because it needs older NumPy and transformers.
comet:
	uv run --project metrics --locked python metrics/score_comet.py

# Rebuild every generated document and table from the results files.
report:
	$(PY) scripts/analyze.py
	$(PY) scripts/distill_report.py
	$(PY) scripts/benchmark_report.py --config configs/benchmark.yaml
	$(SERVING) -m loadtest.report
	$(PY) scripts/comet_report.py
	$(PY) scripts/error_analysis.py
	$(PY) scripts/make_report.py --studies configs/studies/ablation.yaml \
		configs/studies/seeds.yaml --docs
	$(PY) scripts/check_consistency.py

environment:
	$(PY) scripts/record_environment.py
