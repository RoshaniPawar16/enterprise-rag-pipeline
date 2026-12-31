# Enterprise RAG Pipeline

Document question-answering over PDF, DOCX, TXT, and Markdown files built with FastAPI, Qdrant, MinIO, and Streamlit.

Each layer in the pipeline exists to fix a concrete failure mode in the layer before it:

## 1. Document extraction (`src/document_processor.py`)
Plain text extraction drops tabular data from PDFs. `PDFProcessor` (PyMuPDF) and `DOCXProcessor` (`python-docx`) extract tables as Markdown and append them to the page text so alarm codes, port numbers, and thresholds stay searchable.

## 2. Chunking (`src/chunker.py`)
Whole pages dilute vector similarity. `SemanticChunker` (`semchunk`) splits pages into token-bounded chunks with overlap and stores source filename, page number, section headers, and deterministic chunk IDs.

## 3. Hybrid retrieval (`src/embedding_engine.py`, `src/retriever.py`)
Dense embeddings (`BAAI/bge-small-en-v1.5`, 384-dim) handle paraphrased questions but miss exact identifiers like `ALM_PLC_408` or policy figures. `HybridRetriever` merges dense Qdrant results with BM25 (`rank-bm25`, protected by an `RLock`) via weighted Reciprocal Rank Fusion (RRF).

Upserts also write sparse vectors into Qdrant so setting `USE_QDRANT_NATIVE_SPARSE=true` switches `HYBRID` queries to server-side Qdrant `Prefetch` + `Fusion.RRF` without holding the BM25 index in Python memory.

## 4. Two-stage reranking (`src/reranker.py`)
Bi-encoder retrieval scores queries and chunks independently. `LocalCrossEncoderReranker` (`cross-encoder/ms-marco-MiniLM-L-6-v2` via `transformers`, no API key required) plus optional Cohere and Jina adapters re-score top candidates jointly and map results back by candidate index (avoiding duplicate-text collisions).

## 5. Access control, document lifecycle, and MCP (`src/api/main.py`, `src/mcp_server.py`)
Filtering documents after LLM generation still leaks restricted text into the prompt. Upload ACLs (`tenant_id`, `allowed_roles`) are stored in MinIO object metadata (persisting across API restarts) and written into Qdrant payloads at indexing time. Both `/search` and `/query` enforce tenant and role filters before retrieval.

Re-processing a `file_id` clears old chunks first, `DELETE /documents/{file_id}` deletes chunks and raw MinIO objects together, and blocking I/O runs off the FastAPI event loop via `asyncio.to_thread`.

`src/mcp_server.py` exposes `search_documents` and `list_collections` over JSON-RPC 2.0 stdio with the same tenant and role ACL filters so external agents can query the index directly.

## 6. Grounded generation, abstention, and monitoring (`src/llm_service.py`, `monitoring/`)
Retrieved text is untrusted input. `RAGService` wraps each chunk in `<document>` tags with rules to ignore instructions inside source text, tracks real token usage, supports a separate `verifier_backend` to avoid self-grading, and abstains when `min_faithfulness` is set and verification falls below it.

`GET /metrics/prometheus` exposes query counts, abstentions, ingestion counts, indexed chunks, average faithfulness, and latency histograms. An optional `monitoring` profile in `docker-compose.yml` runs Prometheus and a provisioned Grafana dashboard.

---

## Architecture

```
┌──────────────────────────────────────────────────────────┐
│        Streamlit UI (:8501)  /  MCP stdio Server         │
└──────────────────────────────────────────────────────────┘
                             │
                             ▼
┌──────────────────────────────────────────────────────────┐
│                 FastAPI Backend (:8000)                  │
│  /upload · /process · /documents (DELETE) · /search ·    │
│  /query (ACL + citations + verify/abstain) ·             │
│  /metrics · /metrics/prometheus                          │
└──────────────────────────────────────────────────────────┘
          │                  │                  │
          ▼                  ▼                  ▼
┌──────────────────┐ ┌──────────────┐ ┌──────────────────┐
│      Qdrant      │ │ OpenAI/Azure │ │      MinIO       │
│ dense + sparse + │ │   / Ollama   │ │ raw docs + ACL   │
│   ACL filters    │ │ (RAGService) │ │ object metadata  │
└──────────────────┘ └──────────────┘ └──────────────────┘
          │
          ▼ (optional --profile monitoring)
┌──────────────────────────────────────────────────────────┐
│        Prometheus (:9090)  ->  Grafana (:3000)           │
└──────────────────────────────────────────────────────────┘
```

## Tech Stack

| Component | Technology |
|---|---|
| Backend | FastAPI + Pydantic v2 (`asyncio.to_thread` for sync I/O) |
| Frontend | Streamlit |
| Agent Interface | MCP JSON-RPC 2.0 stdio (`src/mcp_server.py`) |
| Dense Embeddings | `BAAI/bge-small-en-v1.5` (384-dim) |
| Sparse Retrieval | Qdrant sparse vectors + `rank-bm25` (`BM25Okapi`) + Weighted RRF |
| Rerankers | Local `cross-encoder/ms-marco-MiniLM-L-6-v2` (optional Cohere / Jina) |
| Vector Store | Qdrant (`v1.12.0`) |
| Document Parsing | PyMuPDF (`fitz`, text + Markdown tables), `python-docx` |
| Chunking | `semchunk` (`SemanticChunker`) |
| LLM Service | `RAGService` (OpenAI `gpt-4o-mini`, Azure OpenAI, or Ollama `llama3.2:3b`) |
| Object Storage | MinIO (raw files + ACL metadata) |
| Monitoring (optional) | Prometheus (`/metrics/prometheus`) + Grafana (`monitoring/`) |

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

Open **http://localhost:8501** (Streamlit UI), **http://localhost:8000/docs** (FastAPI docs), or **http://localhost:3000** (Grafana).

## API Endpoints

```bash
# Health check
curl http://localhost:8000/health

# Upload a document with tenant and role ACLs (stored in MinIO metadata)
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

# RAG Query with citations, verification, and abstention threshold
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "What is the annual leave policy?", "top_k": 5, "verify": true, "min_faithfulness": 0.6, "tenant_id": "acme", "roles": ["all_staff"]}'

# Delete indexed chunks and raw file
curl -X DELETE http://localhost:8000/documents/{file_id}

# JSON and Prometheus metrics
curl http://localhost:8000/metrics
curl http://localhost:8000/metrics/prometheus
```

## Project Structure

```
├── src/
│   ├── api/main.py            # FastAPI backend, MinIO ACL metadata, async offload, delete
│   ├── document_processor.py  # PDF (text + tables), DOCX, TXT, MD extraction
│   ├── chunker.py             # SemanticChunker and presets
│   ├── embedding_engine.py    # HybridEmbedder (BGE-small + SparseVectorizer)
│   ├── retriever.py           # HybridRetriever (Qdrant dense/sparse, BM25, RRF, ACLs)
│   ├── reranker.py            # Local cross-encoder, Cohere, and Jina rerankers
│   ├── llm_service.py         # RAGService (XML boundaries, citations, verify/abstain)
│   ├── mcp_server.py          # MCP stdio JSON-RPC server with ACL enforcement
│   └── evaluation/
│       ├── ir_eval.py         # Deterministic IR + reranking benchmark
│       ├── ragas_eval.py      # LLM-judged RAGAS evaluation runner
│       └── ab_test.py         # Reranking A/B script
├── ui/app.py                  # Streamlit web interface
├── monitoring/                # Prometheus scrape config + Grafana dashboard
├── sample_data/               # Sample handbook + 4-file operational PDF/MD corpus
├── scripts/                   # Setup, Qdrant init, and ops corpus generator
├── tests/                     # Unit, API, ACL, MCP, and evaluation tests
├── EVALUATION.md              # Verified retrieval + reranking numbers and open limits
├── docker-compose.yml
├── requirements.txt
└── LICENSE
```

## Tests and Evaluation

Run offline unit, API, ACL, and MCP tests:

```bash
pytest tests/ -v -m "not slow"
```

Run the retrieval benchmark (runs offline in GitHub Actions CI as a regression gate; add `--use-bge --use-reranker --ops-corpus sample_data/ops_docs` for real neural embeddings and cross-encoder reranking):

```bash
python -m src.evaluation.ir_eval --output tests/evaluation/ir_results.json
```

See [EVALUATION.md](EVALUATION.md) for verified numbers and known limits.

## License

MIT. See [LICENSE](LICENSE).
