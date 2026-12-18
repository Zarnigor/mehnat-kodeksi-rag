# mehnat-kodeksi-rag

A question-answering chatbot over the Labor Code of Uzbekistan (Mehnat kodeksi, 594 chunks
from lex.uz). Answers are in Uzbek, cite articles, and say "Ma'lumot topilmadi" when the code
has no answer. The same data, embeddings and questions go through two vector databases,
**Qdrant** and **Milvus**, so their retrieval quality and speed can be compared with numbers.

![Compare mode: the same question answered from Qdrant and Milvus](docs/screenshot.png)

## Architecture

```mermaid
flowchart LR
    UI["Next.js UI<br/>:3000"] -->|"POST /ask, /ask/compare"| API["FastAPI<br/>:8000"]
    API --> EMB["Embedder<br/>bge-m3 dense + sparse"]
    EMB --> QD[("Qdrant")]
    EMB --> MV[("Milvus")]
    QD -->|"top-k articles<br/>(RRF k=60 for hybrid)"| LLM["LLM<br/>Gemini or Anthropic"]
    MV -->|"top-k articles<br/>(RRF k=60 for hybrid)"| LLM
    LLM -->|"answer + cited sources"| API
    API --> UI
```

- **Embedder:** BAAI/bge-m3 runs locally in the backend. It is loaded once at startup and gives
  a dense (1024-d) and a sparse vector per question.
- **Search:** `dense` uses the dense vector only. `hybrid` searches dense and sparse separately
  in each DB, then fuses both lists in our code with RRF (k=60), per article.
- **Answer:** the LLM gets the retrieved articles and must cite them as `(N-modda)`. Citations
  are checked in code: an answer without a valid citation becomes "Ma'lumot topilmadi" with no
  sources.
- **Compare:** `/ask/compare` embeds the question once and asks both DBs in parallel. If one DB
  is down, the other's answer is still returned.

## Setup

### Requirements

- Docker with Compose v2. Tested on macOS (Apple M5) with OrbStack: Docker 29.8.2, Compose
  v5.5.0, VM with 10 CPUs and 7.8 GiB RAM.
- About 10 GB of disk: backend image 2.5 GB, bge-m3 model 4.3 GB, DB images and data.
- Only for the host steps (prepare, evaluate, tests): Python 3.12 and
  [uv](https://docs.astral.sh/uv/).
- Only for running the UI outside Docker: Node.js and npm.
- An API key for Gemini or Anthropic.

### `.env`

```bash
cp .env.example .env
```

Set the LLM provider, its key and the model:

```bash
LLM_PROVIDER=gemini                 # gemini | anthropic
GEMINI_API_KEY=...                  # for gemini
# ANTHROPIC_API_KEY=...             # for anthropic
LLM_MODEL=gemini-3.5-flash-lite     # a model of the selected provider
```

- `.env.example` ships with `gemini-2.5-flash`. Our test key got a 404 for it ("no longer
  available to new users"); `gemini-3.5-flash-lite` worked.
- For Anthropic, use e.g. `LLM_MODEL=claude-sonnet-5-5`. If `LLM_MODEL` is empty, the
  provider's default is used.
- Everything else in `.env.example` has working defaults. The optional settings are listed
  there, commented out.
- `.env` is git-ignored; never commit keys.

### Start everything

```bash
docker compose up -d --build
```

This starts Qdrant, Milvus (with etcd and MinIO), the backend on :8000 and the UI on :3000.

- **First start:** the backend downloads bge-m3 (~4.3 GB) into the `hf_cache` volume, which
  takes about 5 minutes (293 s in our test). The first image build also takes a few minutes.
- **Later starts:** the model is loaded from the volume and the backend is healthy in about
  15 s.

Wait until every service is healthy:

```bash
docker compose ps
curl -s localhost:8000/health
```

`/health` says `"status": "ok"` when both DBs answer and the LLM key is set.

## Running each step

The DBs start empty. Steps 1–2 fill them once; the data stays in Docker volumes.

### 1. Prepare (host)

```bash
cd backend && uv sync
uv run python -m scripts.prepare
```

This validates `data/labor_code_uz.jsonl`, splits it into chunks (one article per chunk; split
by paragraph above 2000 tokens) and embeds every chunk with bge-m3. The embeddings are cached
in `data/embeddings.npz`, so both DBs get the exact same vectors. This runs on the host and
downloads bge-m3 into the host's Hugging Face cache the first time.

### 2. Ingest

```bash
docker compose exec backend python -m scripts.ingest              # both DBs
docker compose exec backend python -m scripts.ingest --db milvus  # or one DB
```

This loads the cached embeddings into both DBs (idempotent upsert) and waits until each index
is fully built. From the host, `cd backend && uv run python -m scripts.ingest` works too.

### 3. Evaluate (host)

```bash
cd backend
uv run python -m scripts.evaluate                                  # all DBs × modes, 3 runs
uv run python -m scripts.evaluate --db milvus --mode hybrid --runs 5 --top-k 10
```

The benchmark:
- re-creates fresh collections;
- runs the fairness checks and aborts if any fails;
- measures quality, latency, ingest time and RAM;
- writes `results/raw.json` (every run) and `results/report.md`.

It runs on the host because it reads RAM via `docker stats`. Questions are in
`data/eval_questions.jsonl`.

### 4. UI

Open http://localhost:3000.

- **Baza:** pick Qdrant, Milvus, or Taqqoslash (compare, side by side).
- **Rejim:** pick Dense or Hybrid.
- **Header:** the dots show each DB's health.

### Development (without Docker for the app)

```bash
docker compose up -d qdrant milvus                            # DBs only
cd backend && uv run uvicorn app.api.main:app --port 8000     # API
cd frontend && npm install && npm run dev                     # UI on :3000
cd backend && uv run pytest                                   # tests (integration needs DBs)
cd backend && uv run pytest -m "not integration"              # unit tests only
```

The API allows requests only from `FRONTEND_ORIGIN` (default `http://localhost:3000`). The UI's
API URL (`NEXT_PUBLIC_API_URL`) is baked in at build time.

## API

All bodies are JSON. `db` is `qdrant` or `milvus`, `mode` is `dense` or `hybrid` (default),
and `top_k` defaults to 5 (max 20).

### `GET /health`

```bash
curl -s localhost:8000/health
```
```json
{"status": "ok",
 "databases": {"qdrant": {"status": "ok", "count": 594}, "milvus": {"status": "ok", "count": 594}},
 "llm": {"provider": "gemini", "model": "gemini-3.5-flash-lite",
         "api_key_env": "GEMINI_API_KEY", "configured": true}}
```

### `POST /search`

This is retrieval only, with no LLM. Optional `filters: {"article_no": 130}`.

```bash
curl -s -X POST localhost:8000/search -H 'content-type: application/json' \
  -d '{"query": "Sinov muddati qancha?", "db": "qdrant", "mode": "hybrid", "top_k": 3}'
```
```json
{"hits": [
   {"chunk_id": "mk-130", "article_no": 130, "article_key": "130",
    "title": "Dastlabki sinov muddati", "url": "https://lex.uz/uz/docs/-6257288",
    "text": "Dastlabki sinov muddati uch oydan, …", "score": 0.0328},
   {"article_key": "132", "title": "Dastlabki sinov natijasi", "…": "…"},
   {"article_key": "129", "title": "Ishga qabul qilish chogʻidagi dastlabki sinov", "…": "…"}],
 "latency_ms": {"embed": 655.8, "search": 30.2}}
```

### `POST /ask`

This is an answer from one DB. `cited` marks the sources the answer actually cites.

```bash
curl -s -X POST localhost:8000/ask -H 'content-type: application/json' \
  -d '{"question": "Tungi smenada ishlaganga qoʻshimcha haq toʻlanadimi?", "db": "milvus", "mode": "hybrid"}'
```
```json
{"answer": "Ha, tungi vaqtdagi mehnat uchun haq toʻlash kamida bir yarim baravar miqdorida amalga oshiriladi (264-modda).",
 "sources": [
   {"article_no": 264, "article_key": "264", "title": "Tungi vaqtdagi mehnat uchun haq toʻlash",
    "url": "https://lex.uz/uz/docs/-6257288", "score": 0.0328, "cited": true},
   {"article_key": "188", "title": "Tungi vaqtdagi ishning davomiyligi", "cited": false, "…": "…"}],
 "latency_ms": {"embed": 468.5, "retrieval": 20.6, "llm": 2569.1, "total": 3058.2}}
```

### `POST /ask/compare`

This sends the same question to both DBs. A failed DB's entry is
`{"error": "vector_store_unavailable", …}`; the other DB's answer is still returned.

```bash
curl -s -X POST localhost:8000/ask/compare -H 'content-type: application/json' \
  -d '{"question": "Mars sayyorasida ishlash uchun viza kerakmi?", "mode": "hybrid"}'
```
```json
{"qdrant": {"answer": "Ma'lumot topilmadi", "sources": [],
            "latency_ms": {"embed": 392, "retrieval": 54, "llm": 521, "total": 967}},
 "milvus": {"answer": "Ma'lumot topilmadi", "sources": [],
            "latency_ms": {"embed": 392, "retrieval": 9, "llm": 542, "total": 943}}}
```

### Errors

| Status | `error` | When |
|---|---|---|
| 503 | `vector_store_unavailable` | The requested DB is down (`/search`, `/ask`). |
| 503 | `all_vector_stores_unavailable` | Both DBs are down (`/ask/compare`). |
| 503 | `llm_not_configured` | The selected provider's API key is not set. |
| 502 | `llm_error` | The LLM call failed, was refused or was cut off. |

## Results

These come from `results/report.md` (2026-12-18, 20 questions, 3 runs each, top_k=10).
Retrieval only: the LLM is not involved.

| DB | Mode | Recall@1 | Recall@5 | MRR@10 | Search p50 (ms) | Search p95 (ms) | Ingest (s) | RAM idle (MiB) | RAM peak (MiB) |
|---|---|---|---|---|---|---|---|---|---|
| qdrant | dense | 0.500 | 0.700 | 0.599 | 5.1 | 6.6 | 0.74 | 142 | 202 |
| qdrant | hybrid | 0.450 | 0.750 | 0.580 | 10.6 | 13.6 | 0.74 | 142 | 202 |
| milvus | dense | 0.500 | 0.700 | 0.599 | 3.4 | 4.9 | 5.36 | 594 | 666 |
| milvus | hybrid | 0.450 | 0.750 | 0.580 | 8.5 | 12.3 | 5.36 | 594 | 666 |

- **Per DB:** ingest time and RAM are per DB, so both modes show the same value.
- **Latency:** this times only the store search call (including fusion for hybrid).
- **RAM:** this is the sum of the DB's containers (Qdrant: qdrant; Milvus: milvus + etcd +
  minio).
- **Top 5:** Qdrant and Milvus returned the same top 5 (articles and order) for every question
  and mode.

### Quality by type (Recall@5 / MRR)

| type | n | qdrant dense | qdrant hybrid | milvus dense | milvus hybrid |
|---|---|---|---|---|---|
| baseline | 9 | 0.89 / 0.82 | 0.89 / 0.78 | 0.89 / 0.82 | 0.89 / 0.78 |
| hard | 11 | 0.55 / 0.42 | 0.64 / 0.42 | 0.55 / 0.42 | 0.64 / 0.42 |

### Quality by trick (Recall@5 / MRR)

| trick | n | qdrant dense | qdrant hybrid | milvus dense | milvus hybrid |
|---|---|---|---|---|---|
| colloquial | 2 | 1.00 / 0.50 | 1.00 / 0.42 | 1.00 / 0.50 | 1.00 / 0.42 |
| cyrillic | 1 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 |
| euphemism | 1 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 |
| mixed_en_uz | 1 | 1.00 / 0.50 | 1.00 / 0.33 | 1.00 / 0.50 | 1.00 / 0.33 |
| mixed_ru_uz | 1 | 0.00 / 0.00 | 1.00 / 0.33 | 0.00 / 0.00 | 1.00 / 0.33 |
| none | 9 | 0.89 / 0.82 | 0.89 / 0.78 | 0.89 / 0.82 | 0.89 / 0.78 |
| russian | 2 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 |
| scenario | 2 | 0.00 / 0.06 | 0.00 / 0.05 | 0.00 / 0.06 | 0.00 / 0.05 |
| typos | 1 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 |

The full report, with fairness checks, misses per question and the consistency probe, is in
[`results/report.md`](results/report.md).

### End-to-end latency (answer path)

This comes from one browser test in Compare + Hybrid mode with `gemini-3.5-flash-lite`
(2026-12-18). The times are in ms, as returned by the API. Compare embeds once, so both DBs
show the same embed time.

| Question | DB | Embed | Retrieval | LLM | Total | LLM share |
|---|---|---|---|---|---|---|
| Ishga olayotganda sinov muddati qancha bo'lishi mumkin? | Qdrant | 349 | 44 | 3108 | 3500 | 89% |
| | Milvus | 349 | 37 | 969 | 1355 | 72% |
| Nochnoy smenaga doplata qilinadimi? | Qdrant | 321 | 13 | 2223 | 2557 | 87% |
| | Milvus | 321 | 14 | 1743 | 2078 | 84% |
| Mars sayyorasida ishlash uchun viza kerakmi? (out of scope) | Qdrant | 392 | 54 | 521 | 967 | 54% |
| | Milvus | 392 | 9 | 542 | 943 | 57% |

- **LLM:** the LLM call is the largest part of every total. Its time varies between calls (969
  vs 3108 ms for the same question and answer), so it is the LLM, not the DB, that sets the
  difference between the two columns.
- **Retrieval:** 9–54 ms, at most 6% of the total.
- **Embedding:** about 0.3–0.7 s on CPU, once per question.

## Methodology notes

- **Same vectors:** every chunk is embedded once with bge-m3 and cached in
  `data/embeddings.npz`. Both DBs are loaded from that file, and each question is embedded once
  and reused for every DB and mode.
- **Same index and search settings:**
  - Both DBs use cosine and HNSW with M=16, ef_construct=200, ef_search=128.
  - Both use the same top_k, 50 candidates per search leg, and the same payload fields.
  - The settings come from one config object. The benchmark reads M and ef_construct back
    from each DB and checks that they match.
- **Hybrid fusion:** both DBs return dense and sparse candidates separately. Our code fuses
  them with RRF (k=60) at article level, deduplicated by `article_key` (so "8" and "8-1" are
  different articles). Neither DB's built-in hybrid ranking is used.
- **Forced HNSW in Qdrant:** a collection this small would normally be searched exactly
  (brute force). Qdrant is set to `indexing_threshold=1` and `full_scan_threshold=10` so every
  segment builds and uses its HNSW graph. The benchmark aborts if any non-empty segment is
  unindexed.
- **Milvus with Bounded consistency:**
  - All Milvus searches use `consistency_level=Bounded` (`MILVUS_CONSISTENCY_LEVEL`), in the
    API and in the benchmark.
  - Why: the data is static while measuring, Bounded is Milvus' default, and Strong adds a
    timestamp-sync wait to every call (~400 ms dense, ~790 ms hybrid p50 here) without
    changing results.
  - The report has a separate probe of all four levels (Strong, Bounded, Session, Eventually):
    the top 5 is identical at every level.
  - Row counts use Strong.
- **Milvus index-ready delay:**
  - After ingest and flush, Milvus needs more time before every row is in a sealed,
    HNSW-indexed segment. In the benchmark run this took 13.2 s, against 1.0 s for Qdrant.
  - Measuring starts only after this check passes. The ingest times in the table do not
    include this wait.
- **RAM sampling limits:**
  - RAM is read from `docker stats` every ~1–2 s, so short spikes can be missed.
  - Milvus' number includes etcd and MinIO, which it needs in standalone mode.
  - Idle is the median of 3 samples after indexing settled; peak is the maximum sample during
    ingest and search.
- **Only 20 questions:** 9 baseline and 11 hard. Several trick categories have 1–2 questions,
  so one question moves a category's score by 0.5–1.0. Treat the per-trick numbers as
  examples, not rates.
- **One machine:** all numbers come from a single laptop (Apple M5, Docker VM with 10 CPUs and
  7.8 GiB). Latency is a median over 60 searches per DB and mode, after 5 warm-up queries.

## Trade-offs and conclusions

TODO: written by author
