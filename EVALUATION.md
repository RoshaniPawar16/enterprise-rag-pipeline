# RAG Pipeline Evaluation Report

## Why Split Retrieval From Generation

Evaluating retrieval and generation together hides where failures start. If an answer is wrong, it is either:
1. Retrieval missed the required section, or
2. Retrieval found it and the LLM misread or invented facts.

This report separates the two. Retrieval is measured directly with deterministic IR metrics (`Recall@k`, `MRR@5`, `nDCG@5`) against the ground-truth section labels in `tests/evaluation/test_cases.json`. Generation quality (RAGAS) requires an external LLM judge and is kept strictly separate below — no heuristic stand-ins are reported as RAGAS scores.

**Test Set:** `tests/evaluation/test_cases.json` (50 queries over `sample_data/company_handbook.txt`)
- 20 `simple_fact_retrieval`
- 15 `multi_hop`
- 10 `synthesis`
- 5 `adversarial` (4 grounded clarification/correction cases + 1 unanswerable case `adv_001` with `contexts_required: []`)

---

## 1. Deterministic Retrieval Benchmark — Real `BAAI/bge-small-en-v1.5` (Verified on MPS)

Measured with real `BAAI/bge-small-en-v1.5` (384-dim CLS-pooled, L2-normalized dense vectors on Apple Silicon MPS) and `BM25Okapi` via:

```bash
python -m src.evaluation.ir_eval --use-bge --output tests/evaluation/ir_results_bge.json
```

All numbers below come directly from `tests/evaluation/ir_results_bge.json` across the 49 queries with required sections. (GitHub Actions CI also runs the offline `BM25` subset as a fast regression gate via `tests/evaluation/ir_results.json`.)

| Config | Mode | Chunks | Recall@1 | Recall@3 | Recall@5 | MRR@5 | nDCG@5 | p50 (ms) | p95 (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `bm25_raw_250` | sparse | 4 | 0.690 | 0.948 | 1.000 | 0.886 | 0.834 | 0.10 | 0.17 |
| `bm25_raw_120` | sparse | 9 | 0.813 | 0.900 | 0.963 | 0.955 | 0.881 | 0.10 | 0.13 |
| `bm25_contextual_120` | sparse | 15 | 0.667 | 0.803 | 0.840 | 0.872 | 0.829 | 0.10 | 0.13 |
| `dense_contextual_120` | dense (`bge-small`) | 15 | **0.769** | **0.853** | 0.891 | **0.949** | **0.900** | 10.96 | 56.45 |
| `hybrid_rrf_raw_250` | hybrid (`bge-small` + BM25) | 4 | 0.779 | 0.996 | 1.000 | 0.949 | 0.884 | 11.07 | 12.72 |
| `hybrid_rrf_contextual_120` | hybrid (`bge-small` + BM25) | 15 | 0.728 | 0.851 | **0.902** | 0.922 | 0.887 | 10.98 | 12.21 |

### Breakdown by Reasoning Type (15 Section-Level Chunks: BM25 vs BGE-small vs Hybrid RRF)

| Reasoning Type | Cases | BM25 R@5 / MRR@5 | BGE-small Dense R@5 / MRR@5 | Hybrid RRF R@5 / MRR@5 |
|---|---:|---:|---:|---:|
| `simple_fact_retrieval` | 20 | 0.900 / 0.900 | 1.000 / 0.975 | 1.000 / 0.942 |
| `multi_hop` | 15 | 0.900 / 0.867 | 0.933 / 0.933 | 0.933 / 0.889 |
| `synthesis` | 10 | 0.617 / 0.875 | 0.617 / 0.900 | **0.671** / 0.900 |
| `adversarial` (grounded) | 4 | 0.875 / 0.750 | 0.875 / 1.000 | 0.875 / 1.000 |

### What These Numbers Actually Show (Strict Reading)

1. **`Recall@5 = 1.000` on `raw_250` is a corpus-size artifact.** `company_handbook.txt` is ~650 words. At `chunk_size=250`, it splits into 4 chunks total, so `top_k=5` returns the entire file on every query. Looking at `Recall@1` (`0.690` BM25 vs `0.779` Hybrid RRF) exposes ranking errors that `Recall@5` hides.
2. **Real dense embeddings beat BM25 cleanly on paraphrased and adversarial queries.** On the 15 section-level chunks, `BAAI/bge-small-en-v1.5` raised `simple_fact_retrieval` `Recall@5` from `0.900 -> 1.000`, raised `adversarial` `MRR@5` from `0.750 -> 1.000`, and raised overall `Recall@1` from `0.667 -> 0.769` (`~11 ms` p50 query encode latency on MPS vs `0.10 ms` for BM25).
3. **Where Hybrid RRF beats both single retrievers:** On broad `synthesis` queries (needing 3–9 sections), `hybrid_rrf_contextual_120` reached the highest overall `Recall@5` (`0.902`) and highest `synthesis` `Recall@5` (`0.671` vs `0.617` for BM25 alone and `0.617` for BGE alone).
4. **Why `synthesis` still stops at `0.671`:** Queries like `syn_003` require 9 separate sections. With 1 chunk per section and `top_k=5`, the mathematical ceiling for `Recall@5` is `5/9 = 0.556`. Single-shot `top_k=5` retrieval cannot cover broad synthesis questions; those need higher `top_k` or sub-query decomposition.
5. **Corpus limit:** One 650-word handbook still cannot stress-test large-scale retrieval. Next step is adding multi-document PDFs with tables and cross-document distractors.

---

## 2. LLM-Judged Generation (RAGAS) — Pending External API / Local LLM Run

> **Status:** Not run yet. Requires `OPENAI_API_KEY` (or a running local Ollama instance) plus `ragas` installed. `src/evaluation/ragas_eval.py` intentionally raises an error if `ragas` is missing instead of silently substituting word-overlap numbers.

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

**Decision rule for reranking:** Keep two-stage reranking enabled by default only if A/B testing shows a measurable lift in `Context Precision` or `Answer Correctness` that justifies the added latency.

---

## 3. Failure Modes Addressed in Code

| Issue Found | Fix Applied | Verification |
|---|---|---|
| PDF tables extracted but omitted from indexed page text | `PDFProcessor._process_page` appends Markdown tables to `page.text` | `tests/test_document_processor.py` |
| BM25 cache had no thread lock and ignored Qdrant sparse storage | Added `RLock`, wired sparse vectors on upsert, added `native_hybrid_search` | `tests/test_retriever.py` |
| No retrieval-time tenant/role filtering or document deletion | Added `tenant_id` / `roles` filters on `/search` & `/query` + `DELETE /documents/{file_id}` | `tests/test_api.py` |
| Reranker mapped results by text string (dropped duplicate texts) | Switched to index mapping via `rerank_with_scores` | `src/api/main.py`, `src/evaluation/ragas_eval.py` |
| Same model self-graded faithfulness and ignored low scores | Added `verifier_backend`, XML `<document>` isolation, and `min_faithfulness` abstention | `tests/test_llm_service.py` |
| Metrics existed only in RAM with no scraping endpoint | Added `GET /metrics/prometheus` + optional Prometheus/Grafana compose profile | `tests/test_api.py`, `monitoring/` |

---

## How to Run

### Deterministic IR Benchmark (Offline — Runs in CI)
```bash
python -m src.evaluation.ir_eval --output tests/evaluation/ir_results.json
```

### Deterministic IR Benchmark with Real `BAAI/bge-small-en-v1.5`
```bash
python -m src.evaluation.ir_eval --use-bge --output tests/evaluation/ir_results_bge.json
```

### RAGAS + Reranking A/B Test (Requires API Keys)
```bash
python -m src.evaluation.ragas_eval \
  --test-cases tests/evaluation/test_cases.json \
  --output tests/evaluation/results.json \
  --provider openai --model gpt-4o-mini

python -m src.evaluation.ab_test \
  --test-cases tests/evaluation/test_cases.json \
  --output tests/evaluation/ab_results.json
```
