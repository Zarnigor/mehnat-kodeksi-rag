# mehnat-kodeksi-rag

RAG chatbot over the Uzbek Labor Code, comparing Qdrant and Milvus. See `CLAUDE.md` for project rules.

## Phase 1: infrastructure

```bash
cp .env.example .env
docker compose up -d                 # Qdrant, Milvus (+ etcd, MinIO)
docker compose ps                    # wait until all are healthy
cd backend && uv sync
uv run python -m scripts.health_check
```

Host ports (override in `.env`): Qdrant 6333/6334, Milvus 19530/9091, MinIO 9000/9001, backend 8000, frontend 3000. etcd is internal only.

## Phase 2–3: data, embeddings, ingest

```bash
cd backend
uv run python -m scripts.prepare            # validate, chunk, embed (cached in data/embeddings.npz)
uv run python -m scripts.ingest --db all    # or --db qdrant / --db milvus; idempotent
uv run pytest                               # unit + integration (integration needs DBs up)
uv run pytest -m "not integration"          # unit tests only
```

## Phase 4: API

```bash
# set ANTHROPIC_API_KEY (and optionally LLM_MODEL) in .env, then:
cd backend && uv run uvicorn app.api.main:app --port 8000
curl -s localhost:8000/health
curl -s -X POST localhost:8000/ask -H 'content-type: application/json' \
  -d '{"question":"Sinov muddati qancha bo'"'"'lishi mumkin?","db":"qdrant","mode":"hybrid","top_k":5}'
```

Endpoints: `POST /search`, `POST /ask`, `POST /ask/compare`, `GET /health`. The embedding model loads once at startup.

## Phase 5: Web UI

```bash
# 1. DBs up and data ingested (see above), API running on :8000
cd frontend && npm install && npm run dev      # http://localhost:3000
# or in Docker (API URL is baked in at build time):
docker compose up -d --build frontend
```

The API's `FRONTEND_ORIGIN` must match the UI origin (default `http://localhost:3000`).

## Phase 6: Evaluation

```bash
cd backend
uv run python -m scripts.evaluate                      # all DBs × modes, 3 runs per question
uv run python -m scripts.evaluate --db milvus --mode hybrid --runs 5 --top-k 10
```

Re-ingests fresh collections, runs fairness checks (aborts if any fails), then writes
`results/raw.json` (every run) and `results/report.md`.

## Run everything in Docker

```bash
cp .env.example .env            # set ANTHROPIC_API_KEY for answers
docker compose up -d --build    # DBs, backend (:8000), frontend (:3000)
```

The first backend start downloads bge-m3 (~4 GB) into the `hf_cache` volume (~5 min); later
starts load it from there (~15 s). The backend image installs the CPU build of torch.
If the DBs are empty, ingest once: `docker compose exec backend python -m scripts.ingest`
(needs `data/embeddings.npz`, created on the host by `uv run python -m scripts.prepare`).
