# Enterprise RAG Pipeline

Document question-answering over PDF, DOCX, TXT, and Markdown files using FastAPI, Qdrant, MinIO, and Streamlit.

The pipeline starts from a plain retrieval loop and adds each layer only where the previous one breaks:

1. **Extraction (`src/document_processor.py`):** Plain text extraction drops tables. `PDFProcessor` (PyMuPDF) and `DOCXProcessor` (python-docx) extract tables as Markdown and append them to the page text so tabular figures and codes stay searchable.
2. **Chunking (`src/chunker.py`):** Whole pages dilute vector similarity. `SemanticChunker` (`semchunk`) splits pages into bounded chunks with overlap and attaches headers, page numbers, and deterministic chunk IDs.
3. **Hybrid Retrieval (`src/embedding_engine.py`, `src/retriever.py`):** Dense vectors (`BAAI/bge-small-en-v1.5`, 384-dim) handle paraphrasing but miss exact IDs, codes, and policy numbers. `HybridRetriever` combines dense Qdrant search with BM25 (`rank-bm25`, RLock-protected) via weighted Reciprocal Rank Fusion (RRF), and writes sparse vectors into Qdrant so server-side Qdrant RRF (`native_hybrid_search`) is available without holding the corpus in Python memory.
4. **Access Control & Lifecycle (`src/api/main.py`, `src/retriever.py`):** Filtering documents after generation still leaks data into the prompt. `tenant_id` and `roles` are enforced as Qdrant and BM25 filters before retrieval. Re-processing a `file_id` clears old chunks first, and `DELETE /documents/{file_id}` removes chunks and raw storage objects together. Blocking I/O runs off the FastAPI event loop via `asyncio.to_thread`.
5. **Grounded Generation, Verification & Abstention (`src/llm_service.py`):** Retrieved chunks are untrusted text. `RAGService` wraps each chunk in `<document>` tags with explicit rules to ignore instructions inside source text, tracks real token usage, supports a separate `verifier_backend` to avoid self-grading, and abstains when `min_faithfulness` is set and the verification score falls below it.

## Architecture

```
┌──────────────────────────────────────────────────────────┐
│                  Streamlit UI (:8501)                    │
│        Chat · Documents · Live Pipeline Metrics          │
└──────────────────────────────────────────────────────────┘
                             │
                             ▼
┌──────────────────────────────────────────────────────────┐
│                 FastAPI Backend (:8000)                  │
│  /upload · /process · /documents (DELETE) · /search ·    │
│  /query (ACL + citations + verify/abstain) · /metrics    │
└──────────────────────────────────────────────────────────┘
          │                  │                  │
          ▼                  ▼                  ▼
┌──────────────────┐ ┌──────────────┐ ┌──────────────────┐
│      Qdrant      │ │ OpenAI/Azure │ │      MinIO       │
│ dense + sparse + │ │   / Ollama   │ │  raw documents   │
│  ACL filters +   │ │ (RAGService) │ │                  │
│    BM25 RRF      │ │              │ │                  │
└──────────────────┘ └──────────────┘ └──────────────────┘
```

## Tech Stack

| Component | Technology |
|---|---|
| Backend | FastAPI + Pydantic v2 (`asyncio.to_thread` for sync I/O) |
| Frontend | Streamlit |
| Dense Embeddings | `sentence-transformers` (`BAAI/bge-small-en-v1.5`, 384-dim) |
| Sparse Retrieval | Qdrant sparse vectors + `rank-bm25` (`BM25Okapi`) + Weighted RRF |
| Vector Store | Qdrant (`v1.12.0`) |
| Document Parsing | PyMuPDF (`fitz`, text + Markdown tables), `python-docx` |
| Chunking | `semchunk` (`SemanticChunker`) |
| LLM Service | `RAGService` (OpenAI `gpt-4o-mini`, Azure OpenAI, or Ollama `llama3.2:3b`) |
| Optional Reranker | Cohere / Jina (`src/reranker.py`, mapped by candidate index) |
| Object Storage | MinIO |
| Monitoring (optional) | Prometheus (`/metrics/prometheus`) + Grafana dashboard (`monitoring/`) |

## Quick Start

### 1. Clone and configure

```bash
git clone https://github.com/RoshaniPawar16/enterprise-rag-pipeline.git
cd enterprise-rag-pipeline

cp .env.example .env
```

### 2. Configure an LLM provider

Edit `.env` for OpenAI:

```env
LLM_PROVIDER=openai
LLM_MODEL=gpt-4o-mini
OPENAI_API_KEY=sk-your-key-here
```

Or run locally with Ollama:

```env
LLM_PROVIDER=ollama
LLM_MODEL=llama3.2:3b
```

```bash
docker compose --profile local-llm up -d
docker exec -it $(docker ps -qf "name=ollama") ollama pull llama3.2:3b
```

### 3. Start services

```bash
docker compose up -d
```

To include Prometheus (`:9090`) and Grafana (`:3000`, provisioned `RAG Pipeline Overview` dashboard):

```bash
docker compose --profile monitoring up -d
```

Open **http://localhost:8501** (Streamlit UI), **http://localhost:8000/docs** (FastAPI docs), or **http://localhost:3000** (Grafana when `monitoring` profile is enabled).

### 4. Try with the included sample handbook

1. Open the **Documents** tab
2. Upload `sample_data/company_handbook.txt` and click **Upload & Process**
3. Switch to the **Chat** tab and ask:
   - `"What is the annual leave policy?"`
   - `"How does the pension scheme work?"`
   - `"What are the password requirements?"`
   - `"Where are the offices located?"`

## Project Structure

```
├── src/
│   ├── api/main.py            # FastAPI backend, ACL filters, async offload, delete
│   ├── document_processor.py  # PDF (text + tables), DOCX, TXT, MD extraction
│   ├── chunker.py             # SemanticChunker and chunking strategies
│   ├── embedding_engine.py    # HybridEmbedder (BGE-small + SparseVectorizer)
│   ├── retriever.py           # HybridRetriever (Qdrant dense/sparse, BM25, RRF, ACLs)
│   ├── llm_service.py         # RAGService (XML boundaries, citations, verify/abstain)
│   ├── reranker.py            # Optional Cohere / Jina two-stage rerankers
│   └── evaluation/
│       ├── ir_eval.py         # Deterministic IR benchmark (Recall@k, MRR@5, nDCG@5)
│       ├── ragas_eval.py      # LLM-judged RAGAS evaluation runner
│       └── ab_test.py         # Baseline vs reranking A/B script
├── ui/app.py                  # Streamlit web interface
├── monitoring/
│   ├── prometheus.yml         # Scrapes /metrics/prometheus every 15s
│   └── grafana/               # Provisioned datasource + RAG overview dashboard
├── scripts/
│   ├── setup.sh               # Docker setup helper
│   └── initialize_qdrant.py   # Qdrant collection initializer (384-dim)
├── tests/                     # Unit, API, ACL, and evaluation tests
├── sample_data/               # Sample handbook document
├── EVALUATION.md              # Verified IR numbers and open generation benchmarks
├── docker-compose.yml
├── requirements.txt
└── LICENSE
```

## API Endpoints

```bash
# Health check
curl http://localhost:8000/health

# Upload a document with optional tenant and role ACLs
curl -X POST http://localhost:8000/upload \
  -F "file=@sample_data/company_handbook.txt" \
  -F "tenant_id=acme" \
  -F "allowed_roles=hr,all_staff"

# Extract, chunk, embed, and index (idempotent on re-run)
curl -X POST http://localhost:8000/process/{file_id}

# Search with retrieval-time ACL filtering (mode: "hybrid", "dense", or "sparse")
curl -X POST http://localhost:8000/search \
  -H "Content-Type: application/json" \
  -d '{"query": "annual leave policy", "top_k": 5, "mode": "hybrid", "tenant_id": "acme", "roles": ["all_staff"]}'

# RAG Query with citations, verification, and strict abstention threshold
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "What is the annual leave policy?", "top_k": 5, "verify": true, "min_faithfulness": 0.6, "tenant_id": "acme", "roles": ["all_staff"]}'

# Delete a document's chunks and raw file
curl -X DELETE http://localhost:8000/documents/{file_id}

# Live JSON and Prometheus metrics
curl http://localhost:8000/metrics
curl http://localhost:8000/metrics/prometheus
```

## Evaluation & Tests

Run offline unit and API tests (42 tests covering PDF table extraction, DOCX/TXT parsing, chunking, BM25 + RRF, retrieval-time tenant/role isolation, document deletion, abstention, and FastAPI validation):

```bash
pytest tests/ -v -m "not slow"
```

Run the deterministic retrieval benchmark against `tests/evaluation/test_cases.json` (no API key required; also runs as a regression gate in GitHub Actions CI):

```bash
python -m src.evaluation.ir_eval --output tests/evaluation/ir_results.json
```

See [EVALUATION.md](EVALUATION.md) for measured numbers and known limits.

## License

MIT — see [LICENSE](LICENSE).
