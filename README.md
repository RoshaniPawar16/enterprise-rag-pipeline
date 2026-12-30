# Enterprise RAG Pipeline

A document question-answering system built with FastAPI, Qdrant, MinIO, and Streamlit. Upload PDF, DOCX, TXT, or Markdown documents, index them with hybrid dense + BM25 retrieval, and ask questions with grounded citations and optional LLM-based faithfulness verification.

## What It Does

1. **Upload & Extract (`src/document_processor.py`):** Ingests PDF (PyMuPDF), DOCX (python-docx paragraphs and tables), TXT, and Markdown files stored in MinIO.
2. **Chunk (`src/chunker.py`):** Splits extracted pages into token-bounded chunks with overlap and metadata using `SemanticChunker` (`semchunk`).
3. **Hybrid Retrieval (`src/embedding_engine.py`, `src/retriever.py`):** Combines dense semantic search (`BAAI/bge-small-en-v1.5`, 384-dim via Qdrant) with lexical BM25 sparse retrieval (`rank-bm25` `BM25Okapi`) merged via weighted Reciprocal Rank Fusion (RRF).
4. **Grounded Generation & Verification (`src/llm_service.py`):** `RAGService` generates answers with `[Source N]` citations using OpenAI, Azure OpenAI, or local Ollama, and runs an optional faithfulness verification pass (`verify=True`) returning a `faithfulness_score` (`0.0–1.0`) and `verified` flag.

## Architecture

```
┌──────────────────────────────────────────────┐
│            Streamlit UI (:8501)              │
│   Chat · Documents · Live Pipeline Metrics   │
└──────────────────────────────────────────────┘
                       │
                       ▼
┌──────────────────────────────────────────────┐
│           FastAPI Backend (:8000)            │
│  /upload /process /search /query /metrics    │
└──────────────────────────────────────────────┘
        │              │              │
        ▼              ▼              ▼
┌─────────────┐ ┌─────────────┐ ┌─────────────┐
│   Qdrant    │ │  OpenAI /   │ │    MinIO    │
│  (dense +   │ │   Ollama    │ │   (raw      │
│  BM25 RRF)  │ │ (RAGService)│ │  documents) │
└─────────────┘ └─────────────┘ └─────────────┘
```

## Tech Stack

| Component | Technology |
|-----------|------------|
| Backend | FastAPI + Pydantic v2 |
| Frontend | Streamlit |
| Dense Embeddings | `sentence-transformers` (`BAAI/bge-small-en-v1.5`, 384-dim) |
| Sparse Retrieval | `rank-bm25` (`BM25Okapi`) + Weighted RRF |
| Vector Store | Qdrant |
| Document Parsing | PyMuPDF (`fitz`), `python-docx` |
| Chunking | `semchunk` (`SemanticChunker`) |
| LLM Service | `RAGService` (OpenAI, Azure OpenAI, or Ollama) |
| Optional Reranker | Cohere (`src/reranker.py`, enabled when `COHERE_API_KEY` is set) |
| Object Storage | MinIO |

## Quick Start

### 1. Clone and configure

```bash
git clone https://github.com/RoshaniPawar16/enterprise-rag-pipeline.git
cd enterprise-rag-pipeline

cp .env.example .env
```

### 2. Configure an LLM provider

Edit `.env` and add your OpenAI API key:

```env
LLM_PROVIDER=openai
LLM_MODEL=gpt-3.5-turbo
OPENAI_API_KEY=sk-your-key-here
```

Or use local Ollama (free, slower on CPU):

```env
LLM_PROVIDER=ollama
LLM_MODEL=llama3.2:1b
```

```bash
docker compose --profile local-llm up -d
docker exec -it $(docker ps -qf "name=ollama") ollama pull llama3.2:1b
```

### 3. Start the services

```bash
docker compose up -d
```

Open **http://localhost:8501** (Streamlit UI) or **http://localhost:8000/docs** (FastAPI interactive docs).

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
│   ├── api/main.py            # FastAPI backend & endpoints
│   ├── document_processor.py  # PDF, DOCX, TXT, MD extraction
│   ├── chunker.py             # SemanticChunker & chunking strategies
│   ├── embedding_engine.py    # HybridEmbedder (BGE-small + SparseVectorizer)
│   ├── retriever.py           # HybridRetriever (Qdrant dense + BM25Okapi + RRF)
│   ├── llm_service.py         # RAGService (citations + faithfulness verification)
│   ├── reranker.py            # Optional Cohere / Jina two-stage rerankers
│   └── evaluation/            # RAGAS evaluation and A/B testing scripts
├── ui/app.py                  # Streamlit web interface
├── scripts/
│   ├── setup.sh               # Docker setup helper
│   └── initialize_qdrant.py   # Qdrant collection initializer (384-dim)
├── tests/                     # Automated unit and FastAPI tests
├── sample_data/               # Sample handbook document
├── .github/workflows/ci.yml   # GitHub Actions pytest CI
├── docker-compose.yml
├── requirements.txt
└── LICENSE
```

## API Endpoints

```bash
# Health check
curl http://localhost:8000/health

# Upload a document (PDF, DOCX, TXT, or MD)
curl -X POST http://localhost:8000/upload -F "file=@sample_data/company_handbook.txt"

# Extract, chunk, embed, and index (use file_id returned by /upload)
curl -X POST http://localhost:8000/process/{file_id}

# Search (mode: "hybrid", "dense", or "sparse")
curl -X POST http://localhost:8000/search \
  -H "Content-Type: application/json" \
  -d '{"query": "annual leave policy", "top_k": 5, "mode": "hybrid"}'

# RAG Query with citations and faithfulness verification
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "What is the annual leave policy?", "top_k": 5, "verify": true}'

# Live pipeline metrics
curl http://localhost:8000/metrics
```

## Running Tests

```bash
pip install -r requirements.txt
pytest tests/ -v -m "not slow"
```

Fast unit and API tests (document extraction for PDF/DOCX/TXT, chunking, sparse vectorization, BM25 + dense RRF retrieval, `RAGService` verification/citations, and FastAPI endpoints) run offline without external Qdrant, MinIO, or LLM keys. Slow tests that download the `BAAI/bge-small-en-v1.5` model are marked `@pytest.mark.slow`.

## License

MIT — see [LICENSE](LICENSE).
