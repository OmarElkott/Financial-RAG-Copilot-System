FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    HF_HOME=/app/.cache/huggingface

WORKDIR /app

# CPU-only torch: much smaller image than the default CUDA build, and we run on CPU anyway.
# "+cpu" pins the CPU wheel; other dependencies still come from PyPI.
RUN pip install --no-cache-dir torch==2.14.0+cpu \
    --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Bake the embedding and reranker models into the image, so the container starts
# without downloading ~1 GB from Hugging Face on every fresh run.
RUN python -c "from sentence_transformers import SentenceTransformer, CrossEncoder; \
SentenceTransformer('BAAI/bge-small-en-v1.5'); CrossEncoder('BAAI/bge-reranker-base')"

# Code plus the precomputed embeddings (used to fill an empty Qdrant on first start).
COPY pipeline.py .
COPY src/ src/
COPY data/embeddings/ data/embeddings/

EXPOSE 8000

# 1) Index Qdrant only if the collection is empty or missing (no-op on later starts,
#    because Qdrant data lives in a persistent volume). 2) Start the API.
CMD ["sh", "-c", "python pipeline.py --index-only && exec uvicorn api:app --host 0.0.0.0 --port 8000"]
