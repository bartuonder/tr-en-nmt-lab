# gpu: CUDA build of torch. cpu: CPU-only build, used in CI.
TORCH_GROUP ?= gpu
UV_FLAGS := --locked --no-default-groups --group dev --group serve --group $(TORCH_GROUP)

.PHONY: setup lint test smoke

setup:
	uv sync $(UV_FLAGS)

lint:
	uv run $(UV_FLAGS) ruff check .
	uv run $(UV_FLAGS) ruff format --check .

test:
	uv run $(UV_FLAGS) pytest

smoke:
	uv run $(UV_FLAGS) python scripts/smoke.py
