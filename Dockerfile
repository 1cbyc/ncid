FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HOME=/home/user/.cache/huggingface TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2
RUN useradd -m -u 1000 user
WORKDIR /app
COPY release/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
COPY --chown=user:user ncid /app/ncid
COPY --chown=user:user web /app/web
COPY --chown=user:user data /app/data
COPY --chown=user:user reports /app/reports
COPY --chown=user:user artifacts/demo.joblib /app/artifacts/demo.joblib
USER user
EXPOSE 7860
CMD ["uvicorn", "ncid.app:app", "--host", "0.0.0.0", "--port", "7860", "--no-access-log", "--limit-concurrency", "8", "--timeout-keep-alive", "5"]
