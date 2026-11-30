# FastAPI translation service. The model is not part of the image; mount a serving bundle.
FROM ghcr.io/astral-sh/uv:0.13.10@sha256:a3ea1357342c1a4bf9a0c53a3deb1b55379aefa037338d8113d5771efa01774f AS uv

FROM python:3.12.16-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016
COPY --from=uv /uv /usr/local/bin/uv
WORKDIR /app
COPY pyproject.toml uv.lock ./
# The locked serving packages only: no PyTorch and none of the training dependencies.
RUN UV_PYTHON_DOWNLOADS=never UV_LINK_MODE=copy uv sync --locked --no-cache \
    --only-group serve --only-group serve-gpu
COPY src/nmt src/nmt
COPY serving/fastapi_app serving/fastapi_app
ENV PATH=/app/.venv/bin:$PATH \
    PYTHONPATH=/app/src:/app/serving \
    NMT_BUNDLE=/models/student
USER nobody
EXPOSE 8000
HEALTHCHECK --interval=5s --timeout=3s --start-period=60s \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz')"]
# Access logging per request would cost time under load; /metrics counts requests.
CMD ["uvicorn", "fastapi_app.app:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000", \
    "--no-access-log"]
