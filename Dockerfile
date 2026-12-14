# App image: ingest labor_code_uz.jsonl into Qdrant / Weaviate / Milvus and run the eval.
FROM python:3.12-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/models

WORKDIR /app

# Build deps only for wheels that need compiling; removed after install.
RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential curl \
    && rm -rf /var/lib/apt/lists/*

# CPU-only torch keeps the image ~2 GB smaller than the default CUDA build.
COPY requirements.txt .
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch \
    && pip install -r requirements.txt \
    && apt-get purge -y build-essential && apt-get autoremove -y

# Bake the embedding model into the image so every DB is tested with the same weights
# and runs don't depend on the network.
ARG EMBED_MODEL=BAAI/bge-m3
ENV EMBED_MODEL=${EMBED_MODEL}
RUN python -c "from sentence_transformers import SentenceTransformer as S; S('${EMBED_MODEL}')"

COPY src/ ./src/

RUN useradd --create-home --uid 1000 app && chown -R app /app /models
USER app

CMD ["python", "-m", "src.main"]