# Triton Inference Server 2.74.0 with the translator in its Python backend. The model is not part
# of the image; mount a serving bundle.
FROM nvcr.io/nvidia/tritonserver:26.10-py3@sha256:b404f7de5dbeeefe0b17d7d149745a50d0989a25d0d831433b5ba63c716c2fcd
COPY serving/triton_repo/requirements.txt /tmp/requirements.txt
# --no-deps keeps the NumPy of the server image. CTranslate2 needs cuBLAS for CUDA 12, which the
# image does not have.
RUN pip3 install --no-cache-dir --no-deps --break-system-packages -r /tmp/requirements.txt
COPY src/nmt /opt/nmt/nmt
COPY serving/triton_repo/translator /opt/nmt/repository/translator
ENV PYTHONPATH=/opt/nmt:${PYTHONPATH} NMT_BUNDLE=/models/student
USER triton-server
EXPOSE 8000 8002
HEALTHCHECK --interval=5s --timeout=3s --start-period=120s \
    CMD ["curl", "-sf", "http://127.0.0.1:8000/v2/health/ready"]
CMD ["tritonserver", "--model-repository=/opt/nmt/repository"]
