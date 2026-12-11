FROM python:3.12.12-slim@sha256:42f1689d6d6b906c7e829f9d9ec38491550344ac9adc01e464ff9a08df1ffb48
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false CUBLAS_WORKSPACE_CONFIG=:4096:8
WORKDIR /workspace
COPY requirements.lock /tmp/requirements.lock
RUN pip install --no-cache-dir --require-hashes -r /tmp/requirements.lock
RUN useradd --uid 1000 --create-home experiment && mkdir -p artifacts/experiments && \
    chown -R experiment:experiment /workspace
COPY ncid/ ./ncid/
COPY inputs/ ./inputs/
COPY entrypoint.py ./entrypoint.py
USER 1000
ENTRYPOINT ["python", "entrypoint.py"]
CMD ["run", "--inputs", "/workspace/inputs", "--output", "/workspace/artifacts/experiments/gpu-smoke", "--mode", "encoder-smoke", "--device", "cuda"]
