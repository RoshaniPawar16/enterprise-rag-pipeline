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

## 1. Deterministic Retrieval Benchmark (Verified)

Measured offline via:

```bash
python -m src.evaluation.ir_eval --output tests/evaluation/ir_results.json
```

*Note on encoder:* These offline runs use real `BM25Okapi` for sparse retrieval and a deterministic 384-dim hashed bag-of-words cosine encoder for the offline dense column (`--use-bge` switches to `BAAI/bge-small-en-v1.5` when `torch` and `sentence-transformers` are installed). All numbers below come from `tests/evaluation/ir_results.json` across the 49 cases that have required sections.

| Config | Mode | Chunks | Recall@1 | Recall@3 | Recall@5 | MRR@5 | nDCG@5 | p50 (ms) | p95 (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `bm25_raw_250` | sparse | 4 | 0.690 | 0.948 | 1.000 | 0.886 | 0.834 | 0.08 | 0.12 |
| `bm25_raw_120` | sparse | 9 | 0.813 | 0.900 | 0.963 | 0.955 | 0.880 | 0.09 | 0.12 |
| `bm25_contextual_120` | sparse | 15 | 0.667 | 0.803 | 0.840 | 0.872 | 0.829 | 0.10 | 0.14 |
| `dense_contextual_120` | dense | 15 | 0.453 | 0.709 | 0.778 | 0.714 | 0.678 | 0.10 | 0.12 |
| `hybrid_rrf_raw_250` | hybrid | 4 | 0.677 | 0.967 | 1.000 | 0.881 | 0.839 | 0.14 | 0.18 |
| `hybrid_rrf_contextual_120` | hybrid | 15 | 0.524 | 0.713 | 0.756 | 0.763 | 0.706 | 0.18 | 0.22 |

### Breakdown by Reasoning Type (`bm25_contextual_120`, 15 section-level chunks)

| Reasoning Type | Cases | Recall@1 | Recall@3 | Recall@5 | MRR@5 | nDCG@5 |
|---|---:|---:|---:|---:|---:|---:|
| `simple_fact_retrieval` | 20 | 0.900 | 0.900 | 0.900 | 0.900 | 0.900 |
| `multi_hop` | 15 | 0.767 | 0.900 | 0.900 | 0.867 | 0.868 |
| `synthesis` | 10 | 0.169 | 0.485 | 0.617 | 0.875 | 0.672 |
| `adversarial` (grounded) | 4 | 0.375 | 0.750 | 0.875 | 0.750 | 0.724 |

### What These Numbers Actually Show (Strict Reading)

1. **`Recall@5 = 1.000` on `raw_250` is a corpus-size artifact, not strong retrieval.** `company_handbook.txt` is ~650 words. At `chunk_size=250`, it splits into 4 chunks total, so `top_k=5` returns the entire file on every query. Looking at `Recall@1` (0.690 vs 0.813 at `chunk_size=120`) exposes ranking errors that `Recall@5` hides.
2. **Why `synthesis` tops out at `Recall@5 = 0.617` on 15 section chunks:** Queries like `syn_003` require 9 separate sections. With 1 chunk per section and `top_k=5`, the mathematical ceiling for `Recall@5` is `5/9 = 0.556`. Single-shot `top_k=5` retrieval cannot solve broad synthesis queries; those require higher `top_k` or query decomposition across sub-questions.
3. **Why offline `dense` trailed `BM25` here:** The offline dense encoder is a hashed bag-of-words proxy (`crc32` deterministic projection) without learned semantics, so it dilutes BM25 in RRF (`0.756` vs `0.840`). Re-running with `--use-bge` (real `BAAI/bge-small-en-v1.5`) is required to judge true semantic-dense gain.
4. **Corpus limit:** One 650-word text handbook cannot stress-test real retrieval. Next benchmark step is adding multi-document PDFs (with tables and cross-document hard negatives) and expanding the query set.

---

## 2. LLM-Judged Generation (RAGAS) — Pending External API Run

> **Status:** Not run yet. Requires `OPENAI_API_KEY` (or local Ollama) plus `ragas` installed. `src/evaluation/ragas_eval.py` intentionally raises an error if `ragas` is missing instead of silently substituting word-overlap numbers.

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
| PDF tables extracted but omitted from indexed page text | `PDFProcessor._process_page` now appends Markdown tables to `page.text` | `tests/test_document_processor.py` |
| BM25 cache had no thread lock and ignored Qdrant sparse storage | Added `RLock`, wired sparse vectors on upsert, added `native_hybrid_search` | `tests/test_retriever.py` |
| No retrieval-time tenant/role filtering or document deletion | Added `tenant_id` / `roles` filters on `/search` & `/query` + `DELETE /documents/{file_id}` | `tests/test_api.py` |
| Reranker mapped results by text string (dropped duplicate texts) | Switched to index mapping via `rerank_with_scores` | `src/api/main.py`, `src/evaluation/ragas_eval.py` |
| Same model self-graded faithfulness and ignored low scores | Added `verifier_backend`, XML `<document>` isolation, and `min_faithfulness` abstention | `tests/test_llm_service.py` |

---

## How to Run

### Deterministic IR Benchmark (Offline)
```bash
python -m src.evaluation.ir_eval --output tests/evaluation/ir_results.json
```

### Deterministic IR Benchmark with Real BGE Dense Embeddings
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
