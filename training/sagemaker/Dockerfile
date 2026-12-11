FROM python:3.12.12-slim@sha256:42f1689d6d6b906c7e829f9d9ec38491550344ac9adc01e464ff9a08df1ffb48
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false CUBLAS_WORKSPACE_CONFIG=:4096:8 \
    HF_HUB_CACHE=/workspace/model-cache
WORKDIR /workspace
COPY requirements.lock ./requirements.lock
RUN pip install --no-cache-dir --require-hashes --only-binary=:all: -r requirements.lock
COPY ncid/ ./ncid/
COPY inputs/ ./inputs/
COPY model-cache/ ./model-cache/
COPY model-cache.json LICENSE NOTICE DATA-LICENSE ./
RUN mkdir -p artifacts/experiments
ENTRYPOINT ["python", "-m", "ncid.sagemaker_entrypoint"]
CMD ["train"]
