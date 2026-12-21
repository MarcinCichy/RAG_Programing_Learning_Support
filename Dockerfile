FROM python:3.11-slim-bookworm
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    TOKENIZERS_PARALLELISM=false RAG_OFFLINE=1 \
    RAG_INDEX_DIR=/data/index RAG_MODEL_CACHE=/models \
    RAG_CONVERSATIONS_FILE=/data/conversations.json
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt
COPY app.py ai_service.py rag_engine.py api_usage.py index_store.py check_index.py ./
COPY templates ./templates
COPY static ./static
EXPOSE 5010
CMD ["gunicorn", "--bind", "0.0.0.0:5010", "--workers", "1", "--threads", "1", "--timeout", "120", "app:app"]
