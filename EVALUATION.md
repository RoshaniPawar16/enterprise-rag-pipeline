# RAG Pipeline Evaluation Report

## Why Split Retrieval From Generation

Evaluating retrieval and generation together hides where errors start. If an answer is wrong, either:
1. Retrieval missed the required section, or
2. Retrieval found it and the LLM misread or invented facts.

This report separates the two. Retrieval and reranking are measured directly with deterministic IR metrics (`Recall@k`, `MRR@5`, `nDCG@5`) on two corpora:
- Handbook set: `tests/evaluation/test_cases.json` (50 queries over `sample_data/company_handbook.txt`: 20 simple fact, 15 multi-hop, 10 synthesis, 5 adversarial).
- Multi-doc operational set: `tests/evaluation/ops_test_cases.json` (20 queries over 4 files in `sample_data/ops_docs/`: 3 Markdown runbooks + a 2-page PDF with bordered alarm-code and port tables; 18 grounded + 2 unanswerable).

Generation metrics (RAGAS) require an external LLM judge and are kept separate below. Heuristic word-overlap scores are never reported as RAGAS.

---

## 1. Handbook Benchmark (`BAAI/bge-small-en-v1.5` + Local Cross-Encoder, MPS)

Measured via:

```bash
python -m src.evaluation.ir_eval \
  --use-bge --use-reranker \
  --ops-corpus sample_data/ops_docs \
  --output tests/evaluation/ir_results_bge.json
```

Numbers come directly from `tests/evaluation/ir_results_bge.json` across the 49 handbook queries with required sections. Dense encoder: `BAAI/bge-small-en-v1.5` (384-dim). Reranker: `cross-encoder/ms-marco-MiniLM-L-6-v2` (top-12 hybrid candidates reranked to top-5).

| Config | Mode | Chunks | Recall@1 | Recall@3 | Recall@5 | MRR@5 | nDCG@5 | p50 (ms) | p95 (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `bm25_raw_250` | sparse | 4 | 0.690 | 0.948 | 1.000 | 0.886 | 0.834 | 0.09 | 0.12 |
| `bm25_raw_120` | sparse | 9 | 0.813 | 0.900 | 0.963 | 0.955 | 0.880 | 0.10 | 0.13 |
| `bm25_contextual_120` | sparse | 15 | 0.667 | 0.803 | 0.840 | 0.872 | 0.829 | 0.11 | 0.14 |
| `dense_contextual_120` | dense (`bge-small`) | 15 | 0.769 | 0.853 | 0.891 | 0.949 | 0.900 | 4.81 | 6.16 |
| `hybrid_rrf_raw_250` | hybrid (`bge` + BM25) | 4 | 0.779 | 0.996 | 1.000 | 0.949 | 0.884 | 4.84 | 5.23 |
| `hybrid_rrf_contextual_120` | hybrid (`bge` + BM25) | 15 | 0.728 | 0.851 | 0.902 | 0.922 | 0.887 | 4.87 | 5.63 |
| `hybrid_multi_query_120` | hybrid + sub-query split | 15 | 0.717 | 0.841 | 0.902 | 0.908 | 0.878 | 6.03 | 99.48 |
| `hybrid_reranked_120` | hybrid + cross-encoder | 15 | **0.786** | **0.871** | **0.905** | **0.961** | **0.921** | 44.02 | 48.27 |

### Breakdown by Reasoning Type (15 Section-Level Chunks)

| Reasoning Type | Cases | BM25 R@5 / MRR@5 | BGE-small R@5 / MRR@5 | Hybrid RRF R@5 / MRR@5 | Hybrid + Reranker R@5 / MRR@5 |
|---|---:|---:|---:|---:|---:|
| `simple_fact_retrieval` | 20 | 0.900 / 0.900 | 1.000 / 0.975 | 1.000 / 0.942 | **1.000 / 1.000** |
| `multi_hop` | 15 | 0.900 / 0.867 | 0.933 / 0.933 | 0.933 / 0.889 | **0.967 / 0.956** |
| `synthesis` | 10 | 0.617 / 0.875 | 0.617 / 0.900 | **0.671** / 0.900 | 0.635 / 0.875 |
| `adversarial` (grounded) | 4 | 0.875 / 0.750 | 0.875 / 1.000 | 0.875 / 1.000 | 0.875 / 1.000 |

---

## 2. Multi-Document Operational Corpus (`sample_data/ops_docs/`, PDF Tables + Markdown)

4 files (13 chunks total): `alarm_codes_table.pdf` (2 pages with bordered tables), `vacuum_controls_runbook.md`, `deployment_security_policy.md`, and `monitoring_slo_guide.md`. Evaluated on the 18 grounded queries in `tests/evaluation/ops_test_cases.json` (12 single-file + 6 cross-document 2-file queries; 2 unanswerable queries excluded from recall).

| Config | Chunks | Recall@1 | Recall@3 | Recall@5 | MRR@5 | nDCG@5 | p50 (ms) | p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `ops_bm25` | 13 | 0.833 | 1.000 | 1.000 | 1.000 | 1.000 | 0.13 | 0.22 |
| `ops_dense` (`bge-small`) | 13 | 0.833 | 1.000 | 1.000 | 1.000 | 0.982 | 5.22 | 7.54 |
| `ops_hybrid_rrf` | 13 | 0.833 | 1.000 | 1.000 | 1.000 | 0.987 | 5.30 | 6.30 |
| `ops_hybrid_multi_query` | 13 | 0.833 | 1.000 | 1.000 | 1.000 | 0.987 | 10.13 | 19.36 |
| `ops_hybrid_reranked` | 13 | 0.833 | 1.000 | 1.000 | 1.000 | 0.991 | 46.67 | 160.67 |

---

## 3. What These Numbers Actually Show

1. `Recall@5 = 1.000` on `raw_250` (4 chunks) is a corpus-size artifact, not strong retrieval, because `top_k=5` returns the whole file. On `ops_docs` (13 chunks), `Recall@1 = 0.833` is the exact mathematical ceiling because 6 of 18 queries require 2 separate files (`(12 * 1.0 + 6 * 0.5) / 18 = 0.833`).
2. Local cross-encoder reranking gave the best ranking quality across every handbook metric (`Recall@1` up from `0.728` to `0.786`, `MRR@5` from `0.922` to `0.961`, `nDCG@5` from `0.887` to `0.921`). The latency cost is real: p50 rises from `4.9 ms` to `44.0 ms` on MPS (~39 ms added per query).
3. Rule-based `hybrid_multi_query_120` did not help on the handbook (`MRR@5 = 0.908` vs `0.922` for single-query RRF, with p95 jumping to `99.5 ms`). I kept the method available for testing and left it off by default.
4. Broad `synthesis` queries (`syn_003` needs 9 sections) still cap at `0.671` (RRF) and `0.635` (reranked) at `top_k=5` because a 5-chunk budget cannot cover 9 single-section chunks, while reranking pushes `simple_fact_retrieval` to `1.000` `MRR@5` and `multi_hop` `Recall@5` to `0.967`.
5. Both corpora are still small (15 and 13 chunks). Larger multi-hundred-page benchmarks are needed before drawing conclusions about recall at production scale.

---

## 4. LLM-Judged Generation (RAGAS)

Status: pending an external API key (`OPENAI_API_KEY`) or a running Ollama instance with `ragas` installed. `src/evaluation/ragas_eval.py` raises an error if `ragas` is missing rather than printing heuristic word-overlap numbers.

```bash
docker compose up qdrant -d

python -m src.evaluation.ragas_eval \
  --test-cases tests/evaluation/test_cases.json \
  --output tests/evaluation/results.json \
  --provider openai --model gpt-4o-mini
```

| Metric | Baseline | With Reranking | Target |
|---|---:|---:|---:|
| Faithfulness | pending | pending | > 0.85 |
| Answer Relevancy | pending | pending | > 0.80 |
| Context Precision | pending | pending | > 0.75 |
| Context Recall | pending | pending | > 0.75 |
| Answer Correctness | pending | pending | > 0.75 |

---

## 5. Fixes Verified by Tests

| Issue | Fix | Test |
|---|---|---|
| PDF tables extracted but omitted from indexed text | `PDFProcessor._process_page` appends Markdown tables to `page.text` | `tests/test_document_processor.py`, `tests/test_mcp_and_ops.py` |
| BM25 index had no lock and ignored Qdrant sparse storage | Added `RLock`, wrote sparse vectors on upsert, added `use_native_sparse` routing | `tests/test_retriever.py`, `tests/test_mcp_and_ops.py` |
| Upload ACLs lived in process RAM between `/upload` and `/process` | Stored `tenant_id` and `allowed_roles` in MinIO object metadata | `tests/test_api.py` |
| No document deletion or retrieval-time ACL enforcement | Added `tenant_id` / `roles` filters on `/search`, `/query`, MCP + `DELETE /documents/{file_id}` | `tests/test_api.py`, `tests/test_mcp_and_ops.py` |
| Reranker mapped results by text string (broke on duplicates) | Switched to index mapping via `rerank_with_scores` + added local cross-encoder | `src/api/main.py`, `src/reranker.py` |
| Same model self-graded faithfulness and passed low scores through | Added `verifier_backend`, `<document>` boundaries, and `min_faithfulness` abstention | `tests/test_llm_service.py` |
| Metrics existed only in RAM with no scraper endpoint | Added `GET /metrics/prometheus` + optional Prometheus/Grafana compose profile | `tests/test_api.py`, `monitoring/` |
