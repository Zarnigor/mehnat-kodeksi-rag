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
