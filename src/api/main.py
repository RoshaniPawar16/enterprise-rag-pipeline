"""
Enterprise RAG Pipeline - FastAPI Backend

Endpoints:
- GET  /health              Service readiness check
- POST /upload              Upload PDF, DOCX, TXT, or MD to MinIO
- POST /process/{file_id}   Extract (document_processor), chunk (SemanticChunker),
                            embed (BAAI/bge-small-en-v1.5), index into Qdrant + BM25
- POST /search              Hybrid (dense + BM25 RRF), dense, or sparse search
- POST /query               RAG Q&A with citations, optional reranking, and faithfulness verification
- GET  /collections         List Qdrant collections
- GET  /collections/{name}  Get collection statistics
- GET  /metrics             Runtime pipeline and collection metrics
- POST /feedback            Record user feedback
- GET  /feedback/summary    Aggregate feedback summary
- POST /evaluate            Run RAGAS evaluation suite
"""

import asyncio
import hashlib
import os
import sys
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from functools import lru_cache
from io import BytesIO
from typing import Annotated, Any, Literal

import httpx
import structlog
from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse
from pydantic import BaseModel, ConfigDict, Field
from pydantic_settings import BaseSettings
from tenacity import retry, stop_after_attempt, wait_exponential

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from chunker import ChunkingStrategy, SemanticChunker
from document_processor import process_document_bytes
from retriever import HybridRetriever, SearchMode

logger = structlog.get_logger(__name__)


# ============================================
# Configuration (Pydantic Settings)
# ============================================

class Settings(BaseSettings):
    """Application settings with environment variable support."""

    model_config = ConfigDict(env_file=".env", extra="ignore")

    # Qdrant
    qdrant_host: str = "localhost"
    qdrant_port: int = 6333
    qdrant_collection: str = "enterprise_docs"

    # MinIO
    minio_endpoint: str = "localhost:9000"
    minio_access_key: str = "minioadmin"
    minio_secret_key: str = "minioadmin"
    minio_bucket_raw: str = "raw-documents"

    # LLM
    llm_provider: str = "openai"
    llm_model: str = "gpt-4o-mini"
    openai_api_key: str = ""
    ollama_host: str = "http://localhost:11434"

    # Security / CORS
    cors_origins: str = "http://localhost:8501,http://localhost:3000"

    # Embeddings & Chunking
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    chunk_size: int = 250
    chunk_overlap: int = 40

    # Vector search & reranking
    use_qdrant_native_sparse: bool = False
    reranker_provider: str = ""  # "local", "cohere", "jina", or empty (auto-use cohere if COHERE_API_KEY set)

    # Timeouts
    llm_timeout: int = 60
    search_timeout: int = 30


@lru_cache
def get_settings() -> Settings:
    """Cached settings instance."""
    return Settings()


# ============================================
# Custom Exceptions
# ============================================

class RAGException(Exception):
    """Base exception for RAG pipeline."""

    def __init__(self, message: str, status_code: int = 500):
        self.message = message
        self.status_code = status_code
        super().__init__(message)


class ServiceUnavailable(RAGException):
    """Service not ready."""

    def __init__(self, service: str):
        super().__init__(f"{service} not initialized", status_code=503)


class DocumentNotFound(RAGException):
    """Document not found."""

    def __init__(self, file_id: str):
        super().__init__(f"Document not found: {file_id}", status_code=404)


# ============================================
# Request/Response Models
# ============================================

class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=1000)
    top_k: int = Field(default=5, ge=1, le=50)
    collection: str | None = None
    mode: Literal["hybrid", "dense", "sparse"] = Field(
        default="hybrid",
        description="Search mode: hybrid (dense + BM25 RRF), dense, or sparse (BM25)",
    )
    filters: dict[str, Any] | None = Field(
        default=None,
        description="Optional metadata filters enforced at retrieval time",
    )
    tenant_id: str | None = Field(
        default=None,
        description="Optional tenant scope enforced at retrieval time",
    )
    roles: list[str] | None = Field(
        default=None,
        description="Optional caller roles matched against chunk allowed_roles at retrieval time",
    )


class SearchResult(BaseModel):
    chunk_id: str
    text: str
    score: float
    source_file: str
    page_number: int | None = None
    dense_score: float | None = None
    sparse_score: float | None = None
    rrf_score: float | None = None


class SearchResponse(BaseModel):
    query: str
    results: list[SearchResult]
    total_results: int
    mode: str = "hybrid"
    search_time_ms: float


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=20)
    temperature: float = Field(default=0.1, ge=0.0, le=1.0)
    collection: str | None = None
    mode: Literal["hybrid", "dense", "sparse"] = Field(
        default="hybrid",
        description="Retrieval mode: hybrid, dense, or sparse",
    )
    verify: bool = Field(
        default=True,
        description="Verify generated answer faithfulness against retrieved context",
    )
    min_faithfulness: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="If set and verification score falls below this threshold, abstain instead of returning an ungrounded answer",
    )
    use_reranking: bool = Field(
        default=False,
        description="Enable two-stage retrieval with Cohere reranking (requires COHERE_API_KEY)",
    )
    filters: dict[str, Any] | None = Field(default=None)
    tenant_id: str | None = Field(default=None)
    roles: list[str] | None = Field(default=None)


class Citation(BaseModel):
    index: int
    source_file: str
    page_number: int | None
    text_snippet: str


class QueryResponse(BaseModel):
    query: str
    answer: str
    citations: list[Citation]
    sources: list[SearchResult]
    model: str
    faithfulness_score: float | None = None
    verified: bool = False
    abstained: bool = False
    search_time_ms: float
    generation_time_ms: float
    total_time_ms: float


class DeleteDocumentResponse(BaseModel):
    file_id: str
    chunks_removed: int
    objects_removed: int
    status: str


class UploadResponse(BaseModel):
    file_id: str
    filename: str
    size_bytes: int
    status: str


class ProcessResponse(BaseModel):
    file_id: str
    filename: str
    chunks_created: int
    status: str


class HealthResponse(BaseModel):
    status: str
    timestamp: str
    services: dict[str, str]


class FeedbackRequest(BaseModel):
    query_id: str = Field(..., min_length=1)
    rating: int = Field(..., ge=1, le=5)
    helpful: bool
    comment: str | None = None


class FeedbackResponse(BaseModel):
    status: str
    feedback_id: str


# ============================================
# Runtime Metrics Tracking
# ============================================

class MetricsTracker:
    """In-memory tracker for query latency, faithfulness, ingestion, and Prometheus export."""

    QUERY_BUCKETS = (0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0)
    SEARCH_BUCKETS = (0.01, 0.05, 0.1, 0.25, 0.5, 1.0)

    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self.queries_total: int = 0
        self.abstained_total: int = 0
        self.ingestions_total: int = 0
        self.ingestion_errors_total: int = 0
        self.total_response_time_ms: float = 0.0
        self.total_search_time_ms: float = 0.0
        self.faithfulness_scores: list[float] = []
        self._query_bucket_counts: dict[float, int] = {b: 0 for b in self.QUERY_BUCKETS}
        self._search_bucket_counts: dict[float, int] = {b: 0 for b in self.SEARCH_BUCKETS}

    def record_query(
        self,
        total_time_ms: float,
        faithfulness_score: float | None,
        search_time_ms: float = 0.0,
        abstained: bool = False,
    ) -> None:
        self.queries_total += 1
        if abstained:
            self.abstained_total += 1
        self.total_response_time_ms += total_time_ms
        self.total_search_time_ms += search_time_ms
        total_s = total_time_ms / 1000.0
        search_s = search_time_ms / 1000.0
        for b in self.QUERY_BUCKETS:
            if total_s <= b:
                self._query_bucket_counts[b] += 1
        for b in self.SEARCH_BUCKETS:
            if search_s <= b:
                self._search_bucket_counts[b] += 1
        if faithfulness_score is not None:
            self.faithfulness_scores.append(faithfulness_score)

    def record_ingestion(self, success: bool = True) -> None:
        if success:
            self.ingestions_total += 1
        else:
            self.ingestion_errors_total += 1

    @property
    def avg_response_time_ms(self) -> float:
        if self.queries_total == 0:
            return 0.0
        return round(self.total_response_time_ms / self.queries_total, 2)

    @property
    def avg_faithfulness_score(self) -> float | None:
        if not self.faithfulness_scores:
            return None
        return round(sum(self.faithfulness_scores) / len(self.faithfulness_scores), 4)

    def to_prometheus(self, total_chunks: int = 0) -> str:
        """Render Prometheus text exposition format (version 0.0.4)."""
        lines = [
            "# HELP rag_queries_total Total number of /query requests handled.",
            "# TYPE rag_queries_total counter",
            f"rag_queries_total {self.queries_total}",
            "# HELP rag_abstained_total Total number of queries abstained due to low faithfulness.",
            "# TYPE rag_abstained_total counter",
            f"rag_abstained_total {self.abstained_total}",
            "# HELP rag_ingestions_total Total number of documents processed successfully.",
            "# TYPE rag_ingestions_total counter",
            f"rag_ingestions_total {self.ingestions_total}",
            "# HELP rag_ingestion_errors_total Total number of failed document processing attempts.",
            "# TYPE rag_ingestion_errors_total counter",
            f"rag_ingestion_errors_total {self.ingestion_errors_total}",
            "# HELP rag_indexed_chunks Total indexed chunks currently stored across Qdrant collections.",
            "# TYPE rag_indexed_chunks gauge",
            f"rag_indexed_chunks {total_chunks}",
            "# HELP rag_faithfulness_score_avg Mean verified faithfulness score across verified queries.",
            "# TYPE rag_faithfulness_score_avg gauge",
            f"rag_faithfulness_score_avg {self.avg_faithfulness_score or 0.0}",
            "# HELP rag_query_duration_seconds End-to-end /query latency in seconds.",
            "# TYPE rag_query_duration_seconds histogram",
        ]
        for b in self.QUERY_BUCKETS:
            lines.append(f'rag_query_duration_seconds_bucket{{le="{b}"}} {self._query_bucket_counts[b]}')
        lines.append(f'rag_query_duration_seconds_bucket{{le="+Inf"}} {self.queries_total}')
        lines.append(f"rag_query_duration_seconds_sum {self.total_response_time_ms / 1000.0:.6f}")
        lines.append(f"rag_query_duration_seconds_count {self.queries_total}")

        lines.extend([
            "# HELP rag_search_duration_seconds Retrieval latency inside /query in seconds.",
            "# TYPE rag_search_duration_seconds histogram",
        ])
        for b in self.SEARCH_BUCKETS:
            lines.append(f'rag_search_duration_seconds_bucket{{le="{b}"}} {self._search_bucket_counts[b]}')
        lines.append(f'rag_search_duration_seconds_bucket{{le="+Inf"}} {self.queries_total}')
        lines.append(f"rag_search_duration_seconds_sum {self.total_search_time_ms / 1000.0:.6f}")
        lines.append(f"rag_search_duration_seconds_count {self.queries_total}")
        return "\n".join(lines) + "\n"


metrics_tracker = MetricsTracker()
_feedback_store: list[dict] = []


# ============================================
# Async Service Clients
# ============================================

class AsyncServiceManager:
    """Manages connections to external services and shared pipeline components."""

    def __init__(self):
        self.http_client: httpx.AsyncClient | None = None
        self.retriever = None
        self.rag_service = None
        self.minio_client = None
        self.reranker = None
        self.chunker: SemanticChunker | None = None
        self._initialized = False

    async def initialize(self, settings: Settings):
        """Initialize all service connections."""
        if self._initialized:
            return

        self.http_client = httpx.AsyncClient(
            timeout=httpx.Timeout(30.0),
            limits=httpx.Limits(max_keepalive_connections=20, max_connections=100),
        )

        self.chunker = SemanticChunker(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
            strategy=ChunkingStrategy.SEMANTIC,
        )

        # Initialize retriever
        try:
            self.retriever = HybridRetriever(
                host=settings.qdrant_host,
                port=settings.qdrant_port,
                collection_name=settings.qdrant_collection,
                embedding_model=settings.embedding_model,
                use_native_sparse=settings.use_qdrant_native_sparse,
            )
            logger.info("Retriever initialized")
        except Exception as exc:
            logger.error("Failed to initialize retriever", error=str(exc))

        # Initialize RAGService
        try:
            from llm_service import create_rag_service
            self.rag_service = create_rag_service(
                provider=settings.llm_provider,
                model=settings.llm_model,
            )
            logger.info("RAGService initialized", provider=settings.llm_provider)
        except Exception as exc:
            logger.warning("RAGService not available", error=str(exc))

        # Initialize Reranker (optional: local cross-encoder, Cohere, or Jina)
        try:
            provider = settings.reranker_provider.strip().lower()
            if not provider and os.getenv("COHERE_API_KEY"):
                provider = "cohere"
            if provider:
                from reranker import create_reranker
                self.reranker = create_reranker(provider)
                logger.info("Reranker initialized", provider=provider)
        except Exception as exc:
            logger.info("Reranker not available (optional)", reason=str(exc))

        # Initialize MinIO
        try:
            from minio import Minio
            self.minio_client = Minio(
                settings.minio_endpoint,
                access_key=settings.minio_access_key,
                secret_key=settings.minio_secret_key,
                secure=False,
            )
            if not self.minio_client.bucket_exists(settings.minio_bucket_raw):
                self.minio_client.make_bucket(settings.minio_bucket_raw)
            logger.info("MinIO initialized")
        except Exception as exc:
            logger.error("Failed to initialize MinIO", error=str(exc))

        self._initialized = True

    async def close(self):
        """Close open HTTP connections."""
        if self.http_client:
            await self.http_client.aclose()


services = AsyncServiceManager()


# ============================================
# Dependencies
# ============================================

async def get_retriever():
    if not services.retriever:
        raise ServiceUnavailable("Retriever")
    return services.retriever


async def get_rag_service():
    if not services.rag_service:
        raise ServiceUnavailable("LLM service")
    return services.rag_service


async def get_minio():
    if not services.minio_client:
        raise ServiceUnavailable("Storage")
    return services.minio_client


async def get_chunker(settings: Settings = Depends(get_settings)) -> SemanticChunker:
    if services.chunker is None:
        services.chunker = SemanticChunker(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
            strategy=ChunkingStrategy.SEMANTIC,
        )
    return services.chunker


# ============================================
# Retry Helpers
# ============================================

@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=1, max=10),
    reraise=True,
)
async def search_with_retry(
    retriever,
    query: str,
    top_k: int,
    collection: str,
    mode: SearchMode = SearchMode.HYBRID,
    filters: dict | None = None,
):
    """Execute blocking retrieval off the event loop with automatic retry."""
    return await asyncio.to_thread(
        retriever.search,
        query=query,
        top_k=top_k,
        mode=mode,
        collection=collection,
        filters=filters,
    )


@retry(
    stop=stop_after_attempt(2),
    wait=wait_exponential(multiplier=1, min=2, max=10),
    reraise=True,
)
async def generate_with_retry(
    rag_service,
    query: str,
    sources: list,
    temperature: float,
    verify: bool = True,
    min_faithfulness: float | None = None,
):
    """Generate answer (with optional faithfulness verification) with retry."""
    kwargs: dict[str, Any] = {
        "query": query,
        "sources": sources,
        "temperature": temperature,
        "verify": verify,
    }
    if min_faithfulness is not None:
        kwargs["min_faithfulness"] = min_faithfulness
    return await rag_service.agenerate(**kwargs)


# ============================================
# Lifespan & FastAPI App
# ============================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting RAG API...")
    settings = get_settings()
    await services.initialize(settings)
    logger.info("RAG API ready")
    yield
    logger.info("Shutting down RAG API...")
    await services.close()


app = FastAPI(
    title="Enterprise RAG API",
    version="2.0.0",
    lifespan=lifespan,
)

_cors_origins = [
    origin.strip()
    for origin in get_settings().cors_origins.split(",")
    if origin.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type"],
)


@app.exception_handler(RAGException)
async def rag_exception_handler(request: Request, exc: RAGException):
    return JSONResponse(
        status_code=exc.status_code,
        content={"error": exc.message, "type": type(exc).__name__},
    )


# ============================================
# Health Endpoint
# ============================================

@app.get("/health", response_model=HealthResponse)
async def health():
    """Check readiness of API and downstream services."""
    checks = {
        "api": "healthy",
        "qdrant": "healthy" if services.retriever else "unavailable",
        "storage": "healthy" if services.minio_client else "unavailable",
        "llm": "healthy" if services.rag_service else "unavailable",
    }
    overall = "healthy" if all(v == "healthy" for v in checks.values()) else "degraded"

    return HealthResponse(
        status=overall,
        timestamp=datetime.now(timezone.utc).isoformat(),
        services=checks,
    )


# ============================================
# Search Endpoint
# ============================================

def _to_api_search_result(item) -> SearchResult:
    metadata = getattr(item, "metadata", None) or {}
    return SearchResult(
        chunk_id=str(item.id),
        text=item.text,
        score=float(item.score),
        source_file=metadata.get("source_file", "unknown"),
        page_number=metadata.get("page_number"),
        dense_score=getattr(item, "dense_score", None),
        sparse_score=getattr(item, "sparse_score", None),
        rrf_score=getattr(item, "rrf_score", None),
    )


@app.post("/search", response_model=SearchResponse)
async def search(
    request: SearchRequest,
    retriever=Depends(get_retriever),
    settings: Settings = Depends(get_settings),
):
    """
    Search indexed document chunks using hybrid (dense + BM25 RRF),
    dense-only, or sparse-only (BM25) retrieval.
    """
    start = time.time()
    collection = request.collection or settings.qdrant_collection
    mode = SearchMode(request.mode)
    acl_filters = HybridRetriever.build_acl_filters(
        filters=request.filters,
        tenant_id=request.tenant_id,
        roles=request.roles,
    )

    response = await search_with_retry(
        retriever,
        request.query,
        request.top_k,
        collection,
        mode=mode,
        filters=acl_filters,
    )

    results = [_to_api_search_result(r) for r in response.results]

    return SearchResponse(
        query=request.query,
        results=results,
        total_results=len(results),
        mode=mode.value,
        search_time_ms=(time.time() - start) * 1000,
    )


# ============================================
# Query Endpoint (RAG)
# ============================================

@app.post("/query", response_model=QueryResponse)
async def query(
    request: QueryRequest,
    retriever=Depends(get_retriever),
    rag_service=Depends(get_rag_service),
    settings: Settings = Depends(get_settings),
):
    """
    Answer a question using RAG:
    1. Retrieve relevant chunks (hybrid dense + BM25 RRF by default)
    2. Optionally rerank candidates with Cohere
    3. Generate grounded answer with citations via RAGService
    4. Optionally verify faithfulness when ``verify=True``
    """
    start = time.time()
    collection = request.collection or settings.qdrant_collection
    mode = SearchMode(request.mode)

    # Step 1: Retrieve (with retrieval-time metadata & ACL filters)
    search_start = time.time()
    acl_filters = HybridRetriever.build_acl_filters(
        filters=request.filters,
        tenant_id=request.tenant_id,
        roles=request.roles,
    )
    fetch_k = (
        request.top_k * 4
        if (request.use_reranking and services.reranker)
        else request.top_k
    )
    search_response = await search_with_retry(
        retriever,
        request.query,
        fetch_k,
        collection,
        mode=mode,
        filters=acl_filters,
    )
    search_time = (time.time() - search_start) * 1000

    candidate_results = list(search_response.results)

    # Step 1.5: Optional reranking (map by index, never by text string)
    if request.use_reranking and services.reranker and candidate_results:
        try:
            docs_text = [r.text for r in candidate_results]
            if hasattr(services.reranker, "rerank_with_scores"):
                reranked = await asyncio.to_thread(
                    services.reranker.rerank_with_scores,
                    query=request.query,
                    documents=docs_text,
                    top_k=request.top_k,
                )
                selected_results = [
                    candidate_results[item.index]
                    for item in reranked
                    if 0 <= item.index < len(candidate_results)
                ]
            else:
                reranked_texts = await asyncio.to_thread(
                    services.reranker.rerank,
                    query=request.query,
                    documents=docs_text,
                    top_k=request.top_k,
                )
                selected_results = []
                used_indices: set[int] = set()
                for text in reranked_texts:
                    for idx, cand in enumerate(candidate_results):
                        if idx not in used_indices and cand.text == text:
                            used_indices.add(idx)
                            selected_results.append(cand)
                            break
        except Exception as exc:
            logger.warning("Reranking failed, using original order", error=str(exc))
            selected_results = candidate_results[: request.top_k]
    else:
        selected_results = candidate_results[: request.top_k]

    sources = [
        {"text": r.text, "score": r.score, "metadata": r.metadata}
        for r in selected_results
    ]

    # Step 2: Generate (and verify if requested)
    gen_start = time.time()
    llm_response = await generate_with_retry(
        rag_service,
        request.query,
        sources,
        request.temperature,
        verify=request.verify,
        min_faithfulness=request.min_faithfulness,
    )
    gen_time = (time.time() - gen_start) * 1000

    api_results = [_to_api_search_result(r) for r in selected_results]
    citations = [
        Citation(
            index=c.index,
            source_file=c.source_file,
            page_number=c.page_number,
            text_snippet=c.text_snippet[:200],
        )
        for c in llm_response.citations
    ]

    total_time_ms = (time.time() - start) * 1000
    abstained = getattr(llm_response, "abstained", False)
    metrics_tracker.record_query(
        total_time_ms=total_time_ms,
        faithfulness_score=llm_response.faithfulness_score,
        search_time_ms=search_time,
        abstained=abstained,
    )

    return QueryResponse(
        query=request.query,
        answer=llm_response.answer,
        citations=citations,
        sources=api_results,
        model=llm_response.model,
        faithfulness_score=llm_response.faithfulness_score,
        verified=llm_response.verified,
        abstained=abstained,
        search_time_ms=search_time,
        generation_time_ms=gen_time,
        total_time_ms=total_time_ms,
    )


# ============================================
# Upload Endpoint
# ============================================

@app.post("/upload", response_model=UploadResponse)
async def upload(
    file: Annotated[UploadFile, File(description="Document to upload")],
    tenant_id: Annotated[str | None, Form()] = None,
    allowed_roles: Annotated[str | None, Form()] = None,
    minio=Depends(get_minio),
    settings: Settings = Depends(get_settings),
):
    """Upload a PDF, DOCX, TXT, or MD document to MinIO for processing."""
    if not file.filename:
        raise HTTPException(status_code=400, detail="No filename")

    allowed = {".pdf", ".txt", ".md", ".docx"}
    ext = "." + file.filename.rsplit(".", 1)[-1].lower() if "." in file.filename else ""
    if ext not in allowed:
        raise HTTPException(status_code=400, detail=f"Allowed extensions: {sorted(allowed)}")

    file_id = str(uuid.uuid4())
    object_name = f"{file_id}_{file.filename}"
    content = await file.read()

    minio_metadata: dict[str, str] = {}
    if tenant_id:
        minio_metadata["x-amz-meta-tenant-id"] = tenant_id
    if allowed_roles:
        parsed_roles = [r.strip() for r in allowed_roles.split(",") if r.strip()]
        if parsed_roles:
            minio_metadata["x-amz-meta-allowed-roles"] = ",".join(parsed_roles)

    def _put_with_metadata():
        try:
            minio.put_object(
                settings.minio_bucket_raw,
                object_name,
                BytesIO(content),
                len(content),
                metadata=minio_metadata or None,
            )
        except TypeError:
            minio.put_object(
                settings.minio_bucket_raw,
                object_name,
                BytesIO(content),
                len(content),
            )

    await asyncio.to_thread(_put_with_metadata)

    logger.info("File uploaded", file_id=file_id, filename=file.filename, size=len(content))

    return UploadResponse(
        file_id=file_id,
        filename=file.filename,
        size_bytes=len(content),
        status="uploaded",
    )


# ============================================
# Process & Delete Document Endpoints
# ============================================

def _fetch_minio_object_and_acl(minio, bucket: str, object_name: str) -> tuple[bytes, dict[str, Any]]:
    acl: dict[str, Any] = {}
    if hasattr(minio, "stat_object"):
        try:
            stat = minio.stat_object(bucket, object_name)
            raw_meta = getattr(stat, "metadata", None) or {}
            lower_meta = {k.lower(): v for k, v in raw_meta.items()}
            tenant = lower_meta.get("x-amz-meta-tenant-id")
            roles_csv = lower_meta.get("x-amz-meta-allowed-roles")
            if tenant:
                acl["tenant_id"] = str(tenant)
            if roles_csv:
                roles = [r.strip() for r in str(roles_csv).split(",") if r.strip()]
                if roles:
                    acl["allowed_roles"] = roles
        except Exception as exc:
            logger.debug("Could not read MinIO object metadata", object_name=object_name, error=str(exc))

    response = minio.get_object(bucket, object_name)
    try:
        return response.read(), acl
    finally:
        response.close()
        response.release_conn()


@app.post("/process/{file_id}", response_model=ProcessResponse)
async def process(
    file_id: str,
    minio=Depends(get_minio),
    retriever=Depends(get_retriever),
    chunker: SemanticChunker = Depends(get_chunker),
    settings: Settings = Depends(get_settings),
):
    """
    Process an uploaded document (PDF, DOCX, TXT, MD):
    1. Download raw file bytes from MinIO (off the event loop)
    2. Extract structured page text + tables via ``document_processor.process_document_bytes``
    3. Split pages into chunks via ``SemanticChunker``
    4. Remove prior chunks for this ``file_id`` (idempotent re-indexing)
    5. Embed dense + sparse vectors and upsert into Qdrant + BM25
    """
    objects = await asyncio.to_thread(
        lambda: list(minio.list_objects(settings.minio_bucket_raw, prefix=file_id))
    )
    if not objects:
        raise DocumentNotFound(file_id)

    obj = objects[0]
    filename = obj.object_name.split("_", 1)[1] if "_" in obj.object_name else obj.object_name

    logger.info("Processing document", file_id=file_id, filename=filename)

    content, doc_acl = await asyncio.to_thread(
        _fetch_minio_object_and_acl, minio, settings.minio_bucket_raw, obj.object_name
    )

    try:
        processed_doc = await asyncio.to_thread(process_document_bytes, content, filename)
    except ValueError as exc:
        metrics_tracker.record_ingestion(success=False)
        raise HTTPException(status_code=400, detail=str(exc))

    if not processed_doc.pages or not processed_doc.full_text.strip():
        metrics_tracker.record_ingestion(success=False)
        raise HTTPException(status_code=400, detail="No text extracted from document")

    content_hash = hashlib.sha256(content).hexdigest()[:16]

    def _build_chunks() -> list[dict]:
        records: list[dict] = []
        for page in processed_doc.pages:
            page_chunks = chunker.chunk(
                page.text,
                source_file=filename,
                page_number=page.page_number,
            )
            for idx, chunk in enumerate(page_chunks):
                metadata = {
                    "source_file": filename,
                    "page_number": chunk.metadata.page_number,
                    "semantic_type": chunk.metadata.semantic_type,
                    "importance_score": chunk.metadata.importance_score,
                    "token_count": chunk.metadata.token_count,
                    "headers": chunk.metadata.headers,
                    "file_id": file_id,
                    "content_hash": content_hash,
                    **doc_acl,
                }
                point_id = hashlib.md5(f"{file_id}_{len(records)}_{idx}".encode("utf-8")).hexdigest()
                records.append({
                    "id": point_id,
                    "text": chunk.text,
                    "metadata": metadata,
                })
        return records

    chunk_records = await asyncio.to_thread(_build_chunks)
    if not chunk_records:
        raise HTTPException(status_code=400, detail="No chunks created")

    # Idempotent re-index: remove any previous chunks for this file_id first
    if hasattr(retriever, "delete_document"):
        await asyncio.to_thread(
            retriever.delete_document, file_id, settings.qdrant_collection
        )

    await asyncio.to_thread(
        retriever.upsert_documents,
        chunk_records,
        collection=settings.qdrant_collection,
    )
    metrics_tracker.record_ingestion(success=True)

    logger.info("Document indexed", file_id=file_id, filename=filename, chunks=len(chunk_records))

    return ProcessResponse(
        file_id=file_id,
        filename=filename,
        chunks_created=len(chunk_records),
        status="processed",
    )


@app.delete("/documents/{file_id}", response_model=DeleteDocumentResponse)
async def delete_document(
    file_id: str,
    minio=Depends(get_minio),
    retriever=Depends(get_retriever),
    settings: Settings = Depends(get_settings),
):
    """Remove all indexed chunks (Qdrant + BM25) and raw MinIO objects for a document."""
    objects = await asyncio.to_thread(
        lambda: list(minio.list_objects(settings.minio_bucket_raw, prefix=file_id))
    )
    chunks_removed = 0
    if hasattr(retriever, "delete_document"):
        chunks_removed = await asyncio.to_thread(
            retriever.delete_document, file_id, settings.qdrant_collection
        )

    objects_removed = 0
    for obj in objects:
        if hasattr(minio, "remove_object"):
            await asyncio.to_thread(
                minio.remove_object, settings.minio_bucket_raw, obj.object_name
            )
            objects_removed += 1

    if chunks_removed == 0 and objects_removed == 0:
        raise DocumentNotFound(file_id)

    return DeleteDocumentResponse(
        file_id=file_id,
        chunks_removed=chunks_removed,
        objects_removed=objects_removed,
        status="deleted",
    )


# ============================================
# Collections & Metrics Endpoints
# ============================================

@app.get("/collections")
async def list_collections(retriever=Depends(get_retriever)):
    """List Qdrant vector collections."""
    cols = retriever.client.get_collections()
    return {"collections": [{"name": c.name} for c in cols.collections]}


@app.get("/collections/{name}")
async def get_collection(name: str, retriever=Depends(get_retriever)):
    """Get statistics for a specific Qdrant collection."""
    try:
        info = retriever.client.get_collection(name)
        points_count = getattr(info, "points_count", 0) or 0
        vectors_count = getattr(info, "vectors_count", None)
        if vectors_count is None:
            vectors_count = points_count
        return {
            "name": name,
            "points_count": points_count,
            "vectors_count": vectors_count,
            "status": str(info.status),
        }
    except Exception:
        raise HTTPException(status_code=404, detail=f"Collection not found: {name}")


@app.get("/metrics")
async def get_metrics(settings: Settings = Depends(get_settings)):
    """Return live pipeline metrics and collection counts."""
    collections_info: list[dict] = []
    total_chunks = 0

    if services.retriever is not None:
        try:
            cols = services.retriever.client.get_collections()
            for col in cols.collections:
                try:
                    info = services.retriever.client.get_collection(col.name)
                    points_count = getattr(info, "points_count", 0) or 0
                    vectors_count = getattr(info, "vectors_count", None)
                    if vectors_count is None:
                        vectors_count = points_count
                    total_chunks += points_count
                    collections_info.append({
                        "name": col.name,
                        "points_count": points_count,
                        "vectors_count": vectors_count,
                        "status": str(info.status),
                    })
                except Exception:
                    collections_info.append({
                        "name": col.name,
                        "points_count": 0,
                        "vectors_count": 0,
                        "status": "unknown",
                    })
        except Exception as exc:
            logger.warning("Could not fetch Qdrant metrics", error=str(exc))

    return {
        "collections": collections_info,
        "total_chunks": total_chunks,
        "queries_total": metrics_tracker.queries_total,
        "abstained_total": metrics_tracker.abstained_total,
        "ingestions_total": metrics_tracker.ingestions_total,
        "avg_response_time_ms": metrics_tracker.avg_response_time_ms,
        "avg_faithfulness_score": metrics_tracker.avg_faithfulness_score,
        "llm_provider": settings.llm_provider,
        "llm_model": settings.llm_model,
        "embedding_model": settings.embedding_model,
        "reranker_available": services.reranker is not None,
    }


@app.get("/metrics/prometheus", response_class=PlainTextResponse)
async def get_prometheus_metrics():
    """Expose runtime counters and latency histograms for Prometheus scraping."""
    total_chunks = 0
    if services.retriever is not None:
        try:
            cols = services.retriever.client.get_collections()
            for col in cols.collections:
                try:
                    info = services.retriever.client.get_collection(col.name)
                    total_chunks += getattr(info, "points_count", 0) or 0
                except Exception:
                    pass
        except Exception:
            pass
    return PlainTextResponse(
        content=metrics_tracker.to_prometheus(total_chunks=total_chunks),
        media_type="text/plain; version=0.0.4; charset=utf-8",
    )


# ============================================
# Feedback Endpoints
# ============================================

@app.post("/feedback", response_model=FeedbackResponse)
async def submit_feedback(feedback: FeedbackRequest):
    """Record user feedback for a query response."""
    feedback_id = str(uuid.uuid4())
    entry = {
        "feedback_id": feedback_id,
        "query_id": feedback.query_id,
        "rating": feedback.rating,
        "helpful": feedback.helpful,
        "comment": feedback.comment,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    _feedback_store.append(entry)

    logger.info(
        "Feedback received",
        feedback_id=feedback_id,
        rating=feedback.rating,
        helpful=feedback.helpful,
    )

    return FeedbackResponse(status="recorded", feedback_id=feedback_id)


@app.get("/feedback/summary")
async def feedback_summary():
    """Return aggregate summary of collected user feedback."""
    if not _feedback_store:
        return {"total": 0, "avg_rating": 0, "helpful_pct": 0}

    total = len(_feedback_store)
    avg_rating = sum(f["rating"] for f in _feedback_store) / total
    helpful_count = sum(1 for f in _feedback_store if f["helpful"])

    return {
        "total": total,
        "avg_rating": round(avg_rating, 2),
        "helpful_pct": round(helpful_count / total * 100, 1),
        "rating_distribution": {
            i: sum(1 for f in _feedback_store if f["rating"] == i) for i in range(1, 6)
        },
    }


# ============================================
# Evaluation Endpoint (RAGAS)
# ============================================

@app.post("/evaluate")
async def run_evaluation(
    retriever=Depends(get_retriever),
    rag_service=Depends(get_rag_service),
):
    """Run RAGAS evaluation on tests/evaluation/test_cases.json."""
    try:
        from evaluation.ragas_eval import RAGASEvaluator

        evaluator = RAGASEvaluator(
            rag_pipeline=rag_service,
            retriever=retriever,
            use_reranking=False,
        )

        test_cases_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
            "tests",
            "evaluation",
            "test_cases.json",
        )

        if not os.path.exists(test_cases_path):
            raise HTTPException(status_code=404, detail="Test cases not found")

        report = evaluator.run_evaluation(test_cases_path)

        return {
            "status": "complete",
            "total_cases": report.total_cases,
            "successful_cases": report.successful_cases,
            "scores": {
                "faithfulness": round(report.avg_faithfulness, 4),
                "answer_relevancy": round(report.avg_answer_relevancy, 4),
                "context_precision": round(report.avg_context_precision, 4),
                "context_recall": round(report.avg_context_recall, 4),
                "answer_correctness": round(report.avg_answer_correctness, 4),
            },
            "scores_by_type": report.scores_by_type,
            "failure_modes": report.failure_modes,
        }
    except ImportError as exc:
        raise HTTPException(status_code=500, detail=f"Evaluation module not available: {exc}")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
