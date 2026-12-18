# Retrieval evaluation: Qdrant vs Milvus

## Environment

- **Date (UTC):** 2026-12-18 06:07
- **Host OS:** macOS-26.7.3-arm64-arm-64bit
- **CPU:** Apple M5
- **Host RAM:** 16 GiB
- **Docker VM:** OrbStack, Docker 29.8.2, 10 CPUs, 7.8 GiB RAM
- **Python:** 3.12.16
- **Qdrant server:** 1.13.4
- **Milvus server:** 2.5.6
- **Clients:** qdrant-client 1.13.3, pymilvus 2.5.18

## Setup

- **embedding:** BAAI/bge-m3 (dense 1024-d + sparse), questions embedded once and reused
- **metric:** cosine
- **HNSW:** M=16, ef_construct=200, ef_search=128
- **top_k per search:** 10
- **candidates per leg (candidate_k):** 50
- **hybrid fusion:** RRF k=60 in application code, article-level
- **mrr_cutoff:** 10
- **questions:** 20
- **chunks:** 594
- **runs per question:** 3
- **warm-up queries per DB × mode:** 5
- **run order:** qdrant/dense → qdrant/hybrid → milvus/dense → milvus/hybrid
- **latency_samples:** 3 runs × 20 questions per DB × mode, timing only the store search call (incl. fusion for hybrid)
- **ram_method:** docker stats, sum of the DB's containers (qdrant: qdrant; milvus: milvus+etcd+minio); idle = median of 3 samples after ingest+indexing settled; peak = max sample during ingest and search (~1-2 s sampling interval, short spikes can be missed)

## Fairness checks

- PASS — same chunk count in every collection: qdrant=594, milvus=594, source chunks=594
- PASS — qdrant: HNSW built and used (no exact-search fallback): index=HNSW; 7 non-empty segments, each with its own HNSW graph
- PASS — qdrant: HNSW params read back from the DB match config: M=16, ef_construct=200 (config M=16, ef_construct=200)
- PASS — qdrant: every expected_article_key is ingested: all 22 present
- PASS — milvus: HNSW built and used (no exact-search fallback): index=HNSW; indexed_rows=594 total_rows=594 state=Finished; 2 loaded segments (0 not sealed), 594 of 594 rows in sealed segments
- PASS — milvus: HNSW params read back from the DB match config: M=16, ef_construct=200 (config M=16, ef_construct=200)
- PASS — milvus: every expected_article_key is ingested: all 22 present
- PASS — same search params for every DB: one Settings object for all: ef_search=128, top_k=10, candidate_k=50, rrf_k=60, metric=cosine

### Fairness notes

- Milvus searches run with consistency_level=Strong (adapter setting); with Strong, Milvus waits for a timestamp sync on every search call and the wait is included in the measured latency. Qdrant has no per-query consistency wait (writes were acknowledged with wait=True before searching).
- Segment layout differs by engine design: Qdrant splits the collection into several segments, each with its own HNSW graph; Milvus serves sealed segments (see the HNSW check details for counts).

## Main comparison

| DB | Mode | Recall@1 | Recall@5 | MRR@10 | Search p50 (ms) | Search p95 (ms) | Ingest (s) | RAM idle (MiB) | RAM peak (MiB) |
|---|---|---|---|---|---|---|---|---|---|
| qdrant | dense | 0.500 | 0.700 | 0.599 | 5.1 | 6.2 | 0.78 | 141 | 289 |
| qdrant | hybrid | 0.450 | 0.750 | 0.580 | 10.1 | 14.7 | 0.78 | 141 | 289 |
| milvus | dense | 0.500 | 0.700 | 0.599 | 399.6 | 449.7 | 5.62 | 535 | 746 |
| milvus | hybrid | 0.450 | 0.750 | 0.580 | 797.6 | 1007.4 | 5.62 | 535 | 746 |

Ingest time and RAM are per DB (same value for both modes). Latency: 3 runs × 20 questions per DB × mode, timing only the store search call (incl. fusion for hybrid). RAM: docker stats, sum of the DB's containers (qdrant: qdrant; milvus: milvus+etcd+minio); idle = median of 3 samples after ingest+indexing settled; peak = max sample during ingest and search (~1-2 s sampling interval, short spikes can be missed).

## Quality by type (Recall@5 / MRR)

| type | n | qdrant dense | qdrant hybrid | milvus dense | milvus hybrid |
|---|---|---|---|---|---|
| baseline | 9 | 0.89 / 0.82 | 0.89 / 0.78 | 0.89 / 0.82 | 0.89 / 0.78 |
| hard | 11 | 0.55 / 0.42 | 0.64 / 0.42 | 0.55 / 0.42 | 0.64 / 0.42 |

## Quality by trick (Recall@5 / MRR)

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

## Misses (expected article not in top 5)

### qdrant · dense (6 misses)

| id | question | trick | expected | got top 5 |
|---|---|---|---|---|
| q5 | Nochnoy smenaga doplata qilinadimi? | mixed_ru_uz | 264 | 234, 289, 333, 173, 440 |
| q6 | Yillik ta'til eng kamida necha kun bo'ladi? | – | 217 | 218, 401, 402, 418, 222 |
| q12 | Direktor ertaga kelma dedi, oldindan aytishi shart emasmidi? | scenario | 165 | 454, 145, 160, 510, 137 |
| q14 | uz xohishim bn ketmoqchi edm, zayavleniyani qaytib olsam boladimi | typos | 160 | 325, 143, 364, 326, 324 |
| q16 | Navro'z arafasida ham to'liq 8 soat ishlashim kerakmi? | scenario | 187 | 186, 478, 207, 182, 427 |
| q20 | Boshlig'im menga yoqmaydigan noo'rin gaplar aytib, tegajog'lik qilyapti, qonun himoya qiladimi? | euphemism | 8-1 | 531, 532, 356, 8, 154 |

### qdrant · hybrid (5 misses)

| id | question | trick | expected | got top 5 |
|---|---|---|---|---|
| q6 | Yillik ta'til eng kamida necha kun bo'ladi? | – | 217 | 401, 218, 418, 222, 231 |
| q12 | Direktor ertaga kelma dedi, oldindan aytishi shart emasmidi? | scenario | 165 | 146, 200, 510, 499, 137 |
| q14 | uz xohishim bn ketmoqchi edm, zayavleniyani qaytib olsam boladimi | typos | 160 | 142, 321, 406, 242, 145 |
| q16 | Navro'z arafasida ham to'liq 8 soat ishlashim kerakmi? | scenario | 187 | 193, 427, 188, 478, 181 |
| q20 | Boshlig'im menga yoqmaydigan noo'rin gaplar aytib, tegajog'lik qilyapti, qonun himoya qiladimi? | euphemism | 8-1 | 531, 532, 356, 530, 180 |

### milvus · dense (6 misses)

| id | question | trick | expected | got top 5 |
|---|---|---|---|---|
| q5 | Nochnoy smenaga doplata qilinadimi? | mixed_ru_uz | 264 | 234, 289, 333, 173, 440 |
| q6 | Yillik ta'til eng kamida necha kun bo'ladi? | – | 217 | 218, 401, 402, 418, 222 |
| q12 | Direktor ertaga kelma dedi, oldindan aytishi shart emasmidi? | scenario | 165 | 454, 145, 160, 510, 137 |
| q14 | uz xohishim bn ketmoqchi edm, zayavleniyani qaytib olsam boladimi | typos | 160 | 325, 143, 364, 326, 324 |
| q16 | Navro'z arafasida ham to'liq 8 soat ishlashim kerakmi? | scenario | 187 | 186, 478, 207, 182, 427 |
| q20 | Boshlig'im menga yoqmaydigan noo'rin gaplar aytib, tegajog'lik qilyapti, qonun himoya qiladimi? | euphemism | 8-1 | 531, 532, 356, 8, 154 |

### milvus · hybrid (5 misses)

| id | question | trick | expected | got top 5 |
|---|---|---|---|---|
| q6 | Yillik ta'til eng kamida necha kun bo'ladi? | – | 217 | 401, 218, 418, 222, 231 |
| q12 | Direktor ertaga kelma dedi, oldindan aytishi shart emasmidi? | scenario | 165 | 146, 200, 510, 499, 137 |
| q14 | uz xohishim bn ketmoqchi edm, zayavleniyani qaytib olsam boladimi | typos | 160 | 142, 321, 406, 242, 145 |
| q16 | Navro'z arafasida ham to'liq 8 soat ishlashim kerakmi? | scenario | 187 | 193, 427, 188, 478, 181 |
| q20 | Boshlig'im menga yoqmaydigan noo'rin gaplar aytib, tegajog'lik qilyapti, qonun himoya qiladimi? | euphemism | 8-1 | 531, 532, 356, 530, 180 |

## Questions where Qdrant and Milvus top 5 differ

None: same top 5 (articles and order) for every question and mode.
