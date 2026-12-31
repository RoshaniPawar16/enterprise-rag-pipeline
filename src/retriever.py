"""
Hybrid Retrieval Engine for Enterprise RAG Pipeline

Combines:
- Dense semantic search via Qdrant (default embeddings: BAAI/bge-small-en-v1.5, 384-dim)
- Sparse lexical keyword search via BM25Okapi (rank-bm25) over indexed chunks
- Weighted Reciprocal Rank Fusion (RRF) to merge dense and BM25 rankings
"""

import os
import threading
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import structlog
from qdrant_client import QdrantClient, models
from rank_bm25 import BM25Okapi

from embedding_engine import DEFAULT_EMBEDDING_MODEL, HybridEmbedder, tokenize_text

logger = structlog.get_logger(__name__)


class SearchMode(Enum):
    """Available search modes."""
    DENSE = "dense"    # Semantic vector search only (Qdrant)
    SPARSE = "sparse"  # Keyword search only (BM25Okapi)
    HYBRID = "hybrid"  # Combined dense + BM25 with Reciprocal Rank Fusion


@dataclass
class SearchResult:
    """A single search result with score breakdown and metadata."""
    id: str
    text: str
    score: float
    metadata: dict = field(default_factory=dict)
    dense_score: float | None = None
    sparse_score: float | None = None
    rrf_score: float | None = None

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "text": self.text,
            "score": self.score,
            "metadata": self.metadata,
            "dense_score": self.dense_score,
            "sparse_score": self.sparse_score,
            "rrf_score": self.rrf_score,
        }


@dataclass
class SearchResponse:
    """Complete search response with timing and retrieval diagnostics."""
    query: str
    results: list[SearchResult]
    mode: SearchMode
    total_results: int
    search_time_ms: float
    dense_count: int = 0
    sparse_count: int = 0

    def to_dict(self) -> dict:
        return {
            "query": self.query,
            "results": [r.to_dict() for r in self.results],
            "mode": self.mode.value,
            "total_results": self.total_results,
            "search_time_ms": self.search_time_ms,
            "dense_count": self.dense_count,
            "sparse_count": self.sparse_count,
        }


class HybridRetriever:
    """
    Hybrid retriever combining dense Qdrant vector search with BM25Okapi sparse
    keyword retrieval via Reciprocal Rank Fusion (RRF).
    """

    # Standard RRF damping constant (Cormack et al., 2009)
    RRF_K = 60

    def __init__(
        self,
        host: str | None = None,
        port: int | None = None,
        collection_name: str = "enterprise_docs",
        embedding_model: str = DEFAULT_EMBEDDING_MODEL,
        dense_weight: float = 0.7,
        sparse_weight: float = 0.3,
        use_native_sparse: bool = False,
        client: QdrantClient | None = None,
        embedder: HybridEmbedder | None = None,
    ):
        """
        Initialize the hybrid retriever.

        Args:
            host: Qdrant host
            port: Qdrant port
            collection_name: Default Qdrant collection name
            embedding_model: Dense sentence-transformers model name
            dense_weight: Weight applied to dense RRF rank contribution
            sparse_weight: Weight applied to BM25 sparse RRF rank contribution
            use_native_sparse: When True, HYBRID mode executes server-side Qdrant
                Prefetch + Fusion.RRF against stored sparse vectors instead of
                loading the corpus into Python RAM for rank-bm25
            client: Optional pre-configured QdrantClient (for DI/testing)
            embedder: Optional pre-configured HybridEmbedder (for DI/testing)
        """
        self.host = host or os.getenv("QDRANT_HOST", "localhost")
        self.port = port or int(os.getenv("QDRANT_PORT", 6333))
        self.collection_name = collection_name
        self.dense_weight = dense_weight
        self.sparse_weight = sparse_weight
        self.use_native_sparse = use_native_sparse

        logger.info(
            "Initializing HybridRetriever",
            host=self.host,
            port=self.port,
            collection=collection_name,
            embedding_model=embedding_model,
        )

        self.client = client or QdrantClient(
            host=self.host,
            port=self.port,
            check_compatibility=False,
        )
        self.embedder = embedder or HybridEmbedder(model_name=embedding_model)

        # Per-collection BM25 corpus cache protected by an RLock for multi-threaded API access:
        # _bm25_docs[collection] = {doc_id: {"id", "text", "metadata", "tokens"}}
        # _bm25_indices[collection] = (ordered_doc_ids, BM25Okapi)
        self._bm25_lock = threading.RLock()
        self._bm25_docs: dict[str, dict[str, dict[str, Any]]] = {}
        self._bm25_indices: dict[str, tuple[list[str], BM25Okapi]] = {}

    def ensure_collection(self, collection_name: str | None = None) -> None:
        """Ensure the Qdrant collection exists with dense + native sparse vector configs."""
        collection = collection_name or self.collection_name
        try:
            self.client.get_collection(collection)
        except Exception:
            logger.info(
                "Creating missing Qdrant collection",
                collection=collection,
                dimension=self.embedder.dimension,
            )
            vectors_config = {
                "dense": models.VectorParams(
                    size=self.embedder.dimension,
                    distance=models.Distance.COSINE,
                )
            }
            sparse_config = {"sparse": models.SparseVectorParams()}
            try:
                self.client.create_collection(
                    collection_name=collection,
                    vectors_config=vectors_config,
                    sparse_vectors_config=sparse_config,
                )
            except TypeError:
                # Lightweight test doubles may only accept vectors_config
                self.client.create_collection(
                    collection_name=collection,
                    vectors_config=vectors_config,
                )

    def index_bm25_documents(
        self,
        documents: list[dict[str, Any]],
        collection: str | None = None,
        replace: bool = False,
    ) -> int:
        """
        Add or update chunk documents in the per-collection BM25 index.

        Each dict must contain ``id`` and ``text``, and may contain ``metadata``.
        """
        collection = collection or self.collection_name
        with self._bm25_lock:
            if replace or collection not in self._bm25_docs:
                self._bm25_docs[collection] = {}

            corpus_map = self._bm25_docs[collection]
            for doc in documents:
                doc_id = str(doc["id"])
                text = str(doc.get("text", ""))
                metadata = dict(doc.get("metadata", {}))
                if "text" not in metadata:
                    metadata["text"] = text
                corpus_map[doc_id] = {
                    "id": doc_id,
                    "text": text,
                    "metadata": metadata,
                    "tokens": tokenize_text(text),
                }

            self._rebuild_bm25_index(collection)
            return len(corpus_map)

    def delete_document(
        self,
        file_id: str,
        collection: str | None = None,
    ) -> int:
        """
        Delete all indexed chunks belonging to ``file_id`` from Qdrant and the
        in-memory BM25 cache. Returns number of BM25 chunks removed.
        """
        collection = collection or self.collection_name
        qdrant_filter = self._build_filter({"file_id": file_id})
        if qdrant_filter is not None and hasattr(self.client, "delete"):
            try:
                self.client.delete(
                    collection_name=collection,
                    points_selector=models.FilterSelector(filter=qdrant_filter),
                )
            except Exception as exc:
                logger.warning("Qdrant delete failed", file_id=file_id, error=str(exc))

        removed = 0
        with self._bm25_lock:
            corpus_map = self._bm25_docs.get(collection)
            if corpus_map is not None:
                to_delete = [
                    doc_id
                    for doc_id, doc in corpus_map.items()
                    if doc["metadata"].get("file_id") == file_id
                ]
                for doc_id in to_delete:
                    del corpus_map[doc_id]
                removed = len(to_delete)
                if removed:
                    self._rebuild_bm25_index(collection)

        return removed

    def _rebuild_bm25_index(self, collection: str) -> None:
        """Rebuild the BM25Okapi index from the cached documents of a collection."""
        corpus_map = self._bm25_docs.get(collection, {})
        if not corpus_map:
            self._bm25_indices.pop(collection, None)
            return

        doc_ids = list(corpus_map.keys())
        tokenized_corpus = [corpus_map[doc_id]["tokens"] for doc_id in doc_ids]
        self._bm25_indices[collection] = (doc_ids, BM25Okapi(tokenized_corpus))

    def _ensure_bm25_index(self, collection: str) -> None:
        """Hydrate BM25 index from Qdrant payloads if not yet cached for collection."""
        with self._bm25_lock:
            if collection in self._bm25_docs:
                return

        hydrated: list[dict[str, Any]] = []
        offset = None
        try:
            while True:
                records, next_offset = self.client.scroll(
                    collection_name=collection,
                    limit=256,
                    offset=offset,
                    with_payload=True,
                    with_vectors=False,
                )
                for record in records:
                    payload = dict(record.payload or {})
                    text = str(payload.get("text", ""))
                    if text:
                        hydrated.append({
                            "id": str(record.id),
                            "text": text,
                            "metadata": payload,
                        })
                if next_offset is None or not records:
                    break
                offset = next_offset
        except Exception as exc:
            logger.warning(
                "Could not hydrate BM25 index from Qdrant",
                collection=collection,
                error=str(exc),
            )
            with self._bm25_lock:
                self._bm25_docs[collection] = {}
            return

        self.index_bm25_documents(hydrated, collection=collection, replace=True)
        logger.info(
            "Hydrated BM25 index from Qdrant",
            collection=collection,
            documents=len(hydrated),
        )

    @staticmethod
    def build_acl_filters(
        filters: dict | None = None,
        tenant_id: str | None = None,
        roles: list[str] | None = None,
    ) -> dict | None:
        """Merge caller metadata filters with retrieval-time tenant/RBAC ACLs."""
        merged = dict(filters or {})
        if tenant_id is not None:
            merged["tenant_id"] = tenant_id
        if roles is not None:
            merged["allowed_roles"] = list(roles)
        return merged or None

    def search(
        self,
        query: str,
        top_k: int = 10,
        mode: SearchMode = SearchMode.HYBRID,
        collection: str | None = None,
        filters: dict | None = None,
        score_threshold: float | None = None,
    ) -> SearchResponse:
        """
        Execute a search query in dense, sparse (BM25), or hybrid (RRF) mode.
        """
        collection = collection or self.collection_name
        start_time = time.time()

        logger.info(
            "Executing search",
            query=query[:50],
            mode=mode.value,
            top_k=top_k,
            collection=collection,
        )

        qdrant_filter = self._build_filter(filters) if filters else None

        if mode == SearchMode.DENSE:
            results = self._dense_search(query, top_k, collection, qdrant_filter)
            dense_count, sparse_count = len(results), 0

        elif mode == SearchMode.SPARSE:
            results = self._sparse_search(query, top_k, collection, filters)
            dense_count, sparse_count = 0, len(results)

        elif mode == SearchMode.HYBRID:
            if self.use_native_sparse:
                results = self.native_hybrid_search(
                    query=query,
                    top_k=top_k,
                    collection=collection,
                    filters=filters,
                )
                dense_count, sparse_count = len(results), len(results)
            else:
                results, dense_count, sparse_count = self._hybrid_search(
                    query, top_k, collection, qdrant_filter, filters
                )

        else:
            raise ValueError(f"Unknown search mode: {mode}")

        if score_threshold is not None:
            results = [r for r in results if r.score >= score_threshold]

        final_results = results[:top_k]
        search_time = (time.time() - start_time) * 1000

        logger.info(
            "Search complete",
            mode=mode.value,
            results=len(final_results),
            dense_count=dense_count,
            sparse_count=sparse_count,
            time_ms=f"{search_time:.1f}",
        )

        return SearchResponse(
            query=query,
            results=final_results,
            mode=mode,
            total_results=len(final_results),
            search_time_ms=search_time,
            dense_count=dense_count,
            sparse_count=sparse_count,
        )

    def _dense_search(
        self,
        query: str,
        top_k: int,
        collection: str,
        qdrant_filter: models.Filter | None,
    ) -> list[SearchResult]:
        """Execute dense semantic search against Qdrant."""
        query_embedding = self.embedder.embed_query(query)

        points = self.client.query_points(
            collection_name=collection,
            query=query_embedding.dense.to_list(),
            using="dense",
            query_filter=qdrant_filter,
            limit=top_k,
            with_payload=True,
        ).points

        return [
            SearchResult(
                id=str(p.id),
                text=(p.payload or {}).get("text", ""),
                score=float(p.score),
                metadata=dict(p.payload or {}),
                dense_score=float(p.score),
            )
            for p in points
        ]

    def _sparse_search(
        self,
        query: str,
        top_k: int,
        collection: str,
        filters: dict | None = None,
    ) -> list[SearchResult]:
        """
        Execute real BM25 keyword search using rank-bm25 (BM25Okapi).

        Never falls back to dense search: returns only chunks with positive BM25
        scores matching optional metadata filters.
        """
        query_tokens = tokenize_text(query)
        if not query_tokens:
            return []

        self._ensure_bm25_index(collection)
        with self._bm25_lock:
            if collection not in self._bm25_indices:
                return []

            doc_ids, bm25 = self._bm25_indices[collection]
            corpus_map = self._bm25_docs[collection]
            scores = bm25.get_scores(query_tokens)

            scored: list[tuple[float, dict[str, Any]]] = []
            for doc_id, raw_score in zip(doc_ids, scores):
                score = float(raw_score)
                if score <= 0.0:
                    continue
                doc = corpus_map[doc_id]
                if filters and not self._matches_filters(doc["metadata"], filters):
                    continue
                scored.append((score, doc))

        scored.sort(key=lambda item: item[0], reverse=True)

        return [
            SearchResult(
                id=doc["id"],
                text=doc["text"],
                score=score,
                metadata=dict(doc["metadata"]),
                sparse_score=score,
            )
            for score, doc in scored[:top_k]
        ]

    def _hybrid_search(
        self,
        query: str,
        top_k: int,
        collection: str,
        qdrant_filter: models.Filter | None,
        filters: dict | None,
    ) -> tuple[list[SearchResult], int, int]:
        """Execute dense + BM25 sparse search and merge with Reciprocal Rank Fusion."""
        fetch_k = min(max(top_k * 3, 10), 100)

        dense_results = self._dense_search(query, fetch_k, collection, qdrant_filter)
        sparse_results = self._sparse_search(query, fetch_k, collection, filters)

        fused_results = self._reciprocal_rank_fusion(
            dense_results=dense_results,
            sparse_results=sparse_results,
        )

        return fused_results, len(dense_results), len(sparse_results)

    def _reciprocal_rank_fusion(
        self,
        dense_results: list[SearchResult],
        sparse_results: list[SearchResult],
    ) -> list[SearchResult]:
        """
        Merge dense and sparse rankings using weighted Reciprocal Rank Fusion:

            RRF(d) = w_dense / (K + rank_dense(d)) + w_sparse / (K + rank_sparse(d))
        """
        dense_map: dict[str, tuple[int, SearchResult]] = {
            result.id: (rank, result)
            for rank, result in enumerate(dense_results, start=1)
        }
        sparse_map: dict[str, tuple[int, SearchResult]] = {
            result.id: (rank, result)
            for rank, result in enumerate(sparse_results, start=1)
        }

        all_ids = set(dense_map.keys()) | set(sparse_map.keys())
        fused_pairs: list[tuple[float, SearchResult]] = []

        for doc_id in all_ids:
            rrf_score = 0.0
            dense_score = None
            sparse_score = None
            base_result: SearchResult | None = None

            if doc_id in dense_map:
                dense_rank, dense_res = dense_map[doc_id]
                rrf_score += self.dense_weight / (self.RRF_K + dense_rank)
                dense_score = dense_res.dense_score if dense_res.dense_score is not None else dense_res.score
                base_result = dense_res

            if doc_id in sparse_map:
                sparse_rank, sparse_res = sparse_map[doc_id]
                rrf_score += self.sparse_weight / (self.RRF_K + sparse_rank)
                sparse_score = sparse_res.sparse_score if sparse_res.sparse_score is not None else sparse_res.score
                if base_result is None:
                    base_result = sparse_res

            if base_result is not None:
                fused = SearchResult(
                    id=base_result.id,
                    text=base_result.text,
                    score=rrf_score,
                    metadata=dict(base_result.metadata),
                    dense_score=dense_score,
                    sparse_score=sparse_score,
                    rrf_score=rrf_score,
                )
                fused_pairs.append((rrf_score, fused))

        fused_pairs.sort(key=lambda item: item[0], reverse=True)
        return [result for _, result in fused_pairs]

    @staticmethod
    def expand_multi_hop_queries(query: str, max_subqueries: int = 4) -> list[str]:
        """
        Deterministically split compound synthesis/multi-hop questions into
        focused sub-queries (e.g. comma/colon clauses or 'and' lists) while
        always keeping the original query first.
        """
        import re

        base = query.strip()
        subqueries = [base]

        # Split on colon-introduced lists (e.g. "Compare X: pension, health, and training")
        if ":" in base:
            prefix, tail = base.split(":", 1)
            parts = [p.strip(" ?.") for p in re.split(r",|\band\b", tail) if len(p.strip()) >= 3]
            if len(parts) >= 2:
                for part in parts:
                    candidate = f"{part}"
                    if candidate not in subqueries:
                        subqueries.append(candidate)
        else:
            # Split compound "X and Y" clauses when both halves carry content words
            parts = [p.strip(" ?.") for p in re.split(r"\band\b|\bversus\b|\bvs\.?\b", base, flags=re.IGNORECASE)]
            if len(parts) >= 2 and all(len(p.split()) >= 2 for p in parts):
                for part in parts:
                    if part and part not in subqueries:
                        subqueries.append(part)

        return subqueries[:max_subqueries]

    def multi_query_search(
        self,
        query: str,
        top_k: int = 5,
        mode: SearchMode = SearchMode.HYBRID,
        collection: str | None = None,
        filters: dict | None = None,
    ) -> SearchResponse:
        """
        Retrieve across deterministic sub-queries and merge unique chunks via RRF.
        Improves recall on multi-topic synthesis queries without extra LLM calls.
        """
        start_time = time.time()
        subqueries = self.expand_multi_hop_queries(query)
        if len(subqueries) == 1:
            return self.search(query=query, top_k=top_k, mode=mode, collection=collection, filters=filters)

        rrf_scores: dict[str, float] = {}
        best_result: dict[str, SearchResult] = {}
        per_q_k = max(top_k, 5)

        for sq in subqueries:
            resp = self.search(query=sq, top_k=per_q_k, mode=mode, collection=collection, filters=filters)
            for rank, res in enumerate(resp.results, start=1):
                rrf_scores[res.id] = rrf_scores.get(res.id, 0.0) + 1.0 / (self.RRF_K + rank)
                if res.id not in best_result:
                    best_result[res.id] = res

        ranked = sorted(rrf_scores.items(), key=lambda item: item[1], reverse=True)[:top_k]
        merged = [
            SearchResult(
                id=doc_id,
                text=best_result[doc_id].text,
                score=score,
                metadata=dict(best_result[doc_id].metadata),
                dense_score=best_result[doc_id].dense_score,
                sparse_score=best_result[doc_id].sparse_score,
                rrf_score=score,
            )
            for doc_id, score in ranked
        ]
        elapsed_ms = (time.time() - start_time) * 1000.0
        return SearchResponse(
            query=query,
            results=merged,
            mode=mode,
            total_results=len(merged),
            search_time_ms=elapsed_ms,
            dense_count=len(merged),
            sparse_count=len(merged),
        )

    def native_hybrid_search(
        self,
        query: str,
        top_k: int = 10,
        collection: str | None = None,
        filters: dict | None = None,
    ) -> list[SearchResult]:
        """
        Server-side Qdrant hybrid search (dense + stored sparse vectors fused via
        Qdrant Prefetch + Fusion.RRF). Avoids loading the corpus into Python RAM.
        """
        collection = collection or self.collection_name
        query_embedding = self.embedder.embed_query(query)
        qdrant_filter = self._build_filter(filters) if filters else None
        fetch_k = min(max(top_k * 3, 10), 100)

        sparse_vec = models.SparseVector(
            indices=query_embedding.sparse.indices,
            values=query_embedding.sparse.values,
        )

        points = self.client.query_points(
            collection_name=collection,
            prefetch=[
                models.Prefetch(
                    query=query_embedding.dense.to_list(),
                    using="dense",
                    filter=qdrant_filter,
                    limit=fetch_k,
                ),
                models.Prefetch(
                    query=sparse_vec,
                    using="sparse",
                    filter=qdrant_filter,
                    limit=fetch_k,
                ),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=top_k,
            with_payload=True,
        ).points

        return [
            SearchResult(
                id=str(p.id),
                text=(p.payload or {}).get("text", ""),
                score=float(p.score),
                metadata=dict(p.payload or {}),
                rrf_score=float(p.score),
            )
            for p in points
        ]

    @staticmethod
    def _matches_filters(metadata: dict[str, Any], filters: dict[str, Any]) -> bool:
        """Evaluate Qdrant-style dict filters locally for BM25 candidates (including list-valued ACL fields)."""
        for key, expected in filters.items():
            actual = metadata.get(key)
            if isinstance(expected, dict):
                if "gte" in expected and (actual is None or actual < expected["gte"]):
                    return False
                if "lte" in expected and (actual is None or actual > expected["lte"]):
                    return False
                if "match" in expected:
                    if isinstance(actual, list):
                        if expected["match"] not in actual:
                            return False
                    elif actual != expected["match"]:
                        return False
            elif isinstance(expected, list):
                if isinstance(actual, list):
                    if not (set(actual) & set(expected)):
                        return False
                elif actual not in expected:
                    return False
            else:
                if isinstance(actual, list):
                    if expected not in actual:
                        return False
                elif actual != expected:
                    return False
        return True

    @staticmethod
    def _build_filter(filters: dict) -> models.Filter | None:
        """Build a Qdrant Filter object from a dict specification."""
        conditions = []

        for field_name, value in filters.items():
            if isinstance(value, dict):
                if "gte" in value or "lte" in value:
                    conditions.append(
                        models.FieldCondition(
                            key=field_name,
                            range=models.Range(
                                gte=value.get("gte"),
                                lte=value.get("lte"),
                            ),
                        )
                    )
                elif "match" in value:
                    conditions.append(
                        models.FieldCondition(
                            key=field_name,
                            match=models.MatchValue(value=value["match"]),
                        )
                    )
            elif isinstance(value, list):
                conditions.append(
                    models.FieldCondition(
                        key=field_name,
                        match=models.MatchAny(any=value),
                    )
                )
            else:
                conditions.append(
                    models.FieldCondition(
                        key=field_name,
                        match=models.MatchValue(value=value),
                    )
                )

        return models.Filter(must=conditions) if conditions else None

    def upsert_documents(
        self,
        documents: list[dict],
        collection: str | None = None,
        batch_size: int = 100,
    ) -> dict:
        """
        Embed and upsert documents into Qdrant and update the BM25 sparse index.
        """
        collection = collection or self.collection_name
        start_time = time.time()

        self.ensure_collection(collection)

        texts = [doc["text"] for doc in documents]
        embeddings = list(self.embedder.embed_batch(texts, show_progress=False))

        points = []
        bm25_entries = []
        for idx, (doc, embedding) in enumerate(zip(documents, embeddings)):
            point_id = str(doc.get("chunk_id") or doc.get("id") or idx)
            payload = {
                "text": doc["text"],
                **doc.get("metadata", {}),
            }
            vector_payload: dict[str, Any] = {
                "dense": embedding.dense.to_list(),
                "sparse": models.SparseVector(
                    indices=embedding.sparse.indices,
                    values=embedding.sparse.values,
                ),
            }
            points.append(
                models.PointStruct(
                    id=point_id,
                    vector=vector_payload,
                    payload=payload,
                )
            )
            bm25_entries.append({
                "id": point_id,
                "text": doc["text"],
                "metadata": payload,
            })

            if len(points) >= batch_size:
                self.client.upsert(collection_name=collection, points=points)
                points = []

        if points:
            self.client.upsert(collection_name=collection, points=points)

        self.index_bm25_documents(bm25_entries, collection=collection)
        upsert_time = time.time() - start_time

        logger.info(
            "Upsert complete",
            documents=len(documents),
            collection=collection,
            time_s=f"{upsert_time:.2f}",
        )

        return {
            "documents_upserted": len(documents),
            "collection": collection,
            "time_seconds": upsert_time,
        }


class RetrievalPipeline:
    """High-level retrieval wrapper for RAG generation."""

    def __init__(
        self,
        collection: str = "enterprise_docs",
        default_mode: SearchMode = SearchMode.HYBRID,
        default_top_k: int = 5,
        retriever: HybridRetriever | None = None,
    ):
        self.retriever = retriever or HybridRetriever(collection_name=collection)
        self.default_mode = default_mode
        self.default_top_k = default_top_k

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        mode: SearchMode | None = None,
        filters: dict | None = None,
    ) -> list[dict]:
        """Retrieve relevant documents formatted for RAG generation."""
        response = self.retriever.search(
            query=query,
            top_k=top_k or self.default_top_k,
            mode=mode or self.default_mode,
            filters=filters,
        )

        return [
            {
                "text": r.text,
                "score": r.score,
                "source": r.metadata.get("source_file", "unknown"),
                "page": r.metadata.get("page_number"),
            }
            for r in response.results
        ]

    def retrieve_with_context(
        self,
        query: str,
        top_k: int | None = None,
        context_template: str | None = None,
    ) -> str:
        """Retrieve and format context string for an LLM prompt."""
        results = self.retrieve(query, top_k=top_k)

        if context_template is None:
            context_template = "Source: {source} (Page {page})\n{text}\n"

        context_parts = []
        for i, r in enumerate(results, 1):
            context_parts.append(
                f"[{i}] " + context_template.format(
                    text=r["text"],
                    source=r["source"],
                    page=r.get("page", "N/A"),
                    score=r["score"],
                )
            )

        return "\n".join(context_parts)


def search(
    query: str,
    top_k: int = 5,
    mode: str = "hybrid",
    collection: str = "enterprise_docs",
) -> list[dict]:
    """Quick search helper."""
    retriever = HybridRetriever(collection_name=collection)
    response = retriever.search(
        query=query,
        top_k=top_k,
        mode=SearchMode(mode),
    )
    return [r.to_dict() for r in response.results]
