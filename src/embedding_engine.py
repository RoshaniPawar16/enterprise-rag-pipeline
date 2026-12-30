"""
Embedding Engine for Enterprise RAG Pipeline

Provides dense and sparse text representations for hybrid retrieval:
- Dense embeddings via sentence-transformers (default: BAAI/bge-small-en-v1.5, 384-dim)
- Deterministic sparse lexical term-frequency vectors (BM25-style TF saturation)
- Batch processing and in-memory embedding cache

Note: Corpus-level BM25 IDF scoring is handled by HybridRetriever via rank-bm25.
"""

import hashlib
import re
import time
import zlib
from collections import Counter
from dataclasses import dataclass
from enum import Enum
from typing import Iterator

import numpy as np
import structlog

logger = structlog.get_logger(__name__)

DEFAULT_EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize_text(text: str) -> list[str]:
    """Lowercase alphanumeric tokenizer shared across sparse encoding and BM25."""
    return _TOKEN_RE.findall(text.lower())


class EmbeddingModel(Enum):
    """Supported sentence-transformers dense embedding models."""
    BGE_SMALL = "BAAI/bge-small-en-v1.5"
    MINILM = "sentence-transformers/all-MiniLM-L6-v2"
    E5_SMALL = "intfloat/e5-small-v2"


@dataclass
class DenseEmbedding:
    """Dense vector embedding."""
    vector: np.ndarray
    model: str
    dimension: int

    def to_list(self) -> list[float]:
        return self.vector.tolist()


@dataclass
class SparseEmbedding:
    """Sparse lexical vector embedding (hashed term indices + TF weights)."""
    indices: list[int]
    values: list[float]
    model: str

    def to_dict(self) -> dict:
        return {
            "indices": self.indices,
            "values": self.values,
        }


@dataclass
class HybridEmbedding:
    """Combined dense + sparse embedding for hybrid search."""
    dense: DenseEmbedding
    sparse: SparseEmbedding
    text_hash: str
    processing_time_ms: float


class SparseVectorizer:
    """
    Deterministic lexical sparse vectorizer using BM25-style TF saturation.

    Maps lowercase alphanumeric tokens to stable hashed bucket indices with
    weights ``tf * (k1 + 1) / (tf + k1)``. Requires no external model download.
    """

    def __init__(self, vocab_size: int = 30_000, k1: float = 1.5):
        self.vocab_size = vocab_size
        self.k1 = k1
        self.model_name = f"bm25-tf-hash-{vocab_size}"

    def _hash_token(self, token: str) -> int:
        return zlib.crc32(token.encode("utf-8")) % self.vocab_size

    def encode(self, text: str) -> SparseEmbedding:
        """Encode a single text into a SparseEmbedding."""
        tokens = tokenize_text(text)
        if not tokens:
            return SparseEmbedding(indices=[], values=[], model=self.model_name)

        counts = Counter(tokens)
        bucket_weights: dict[int, float] = {}
        for token, tf in counts.items():
            idx = self._hash_token(token)
            weight = (tf * (self.k1 + 1.0)) / (tf + self.k1)
            bucket_weights[idx] = bucket_weights.get(idx, 0.0) + weight

        sorted_items = sorted(bucket_weights.items())
        return SparseEmbedding(
            indices=[idx for idx, _ in sorted_items],
            values=[round(val, 6) for _, val in sorted_items],
            model=self.model_name,
        )

    def encode_batch(self, texts: list[str]) -> list[SparseEmbedding]:
        """Encode a list of texts into SparseEmbeddings."""
        return [self.encode(text) for text in texts]


class HybridEmbedder:
    """
    Hybrid embedder combining dense sentence-transformers embeddings
    (default: BAAI/bge-small-en-v1.5, 384-dim) with lexical SparseVectorizer.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        device: str | None = None,
        batch_size: int = 32,
        cache_embeddings: bool = True,
        dense_model=None,
        sparse_model: SparseVectorizer | None = None,
    ):
        """
        Initialize the hybrid embedder.

        Args:
            model_name: HuggingFace sentence-transformers model name
            device: Device to use (cuda, mps, cpu, or None for auto)
            batch_size: Batch size for dense embedding generation
            cache_embeddings: Cache single-text embeddings in memory
            dense_model: Optional pre-initialized dense model (useful for testing)
            sparse_model: Optional SparseVectorizer instance
        """
        self.model_name = model_name
        self.batch_size = batch_size
        self.cache_embeddings = cache_embeddings
        self._cache: dict[str, HybridEmbedding] = {}

        if device is None:
            self.device = self._detect_device()
        else:
            self.device = device

        self.sparse_model = sparse_model or SparseVectorizer()

        if dense_model is not None:
            self.dense_model = dense_model
            self.dimension = self.dense_model.get_sentence_embedding_dimension()
        else:
            logger.info(
                "Initializing HybridEmbedder",
                model=model_name,
                device=self.device,
                batch_size=batch_size,
            )
            self._init_dense_model()

    @staticmethod
    def _detect_device() -> str:
        """Auto-detect available compute device without hard-failing if torch is absent."""
        try:
            import torch
            if torch.cuda.is_available():
                return "cuda"
            if torch.backends.mps.is_available():
                return "mps"
        except ImportError:
            pass
        return "cpu"

    def _init_dense_model(self):
        """Initialize dense SentenceTransformer model."""
        from sentence_transformers import SentenceTransformer

        self.dense_model = SentenceTransformer(
            self.model_name,
            device=self.device,
        )
        self.dimension = self.dense_model.get_sentence_embedding_dimension()
        logger.info(
            "Dense model initialized",
            model=self.model_name,
            dimension=self.dimension,
        )

    @staticmethod
    def _compute_hash(text: str) -> str:
        """Compute deterministic content hash for caching."""
        return hashlib.md5(text.encode("utf-8")).hexdigest()

    def embed(self, text: str) -> HybridEmbedding:
        """Generate dense + sparse hybrid embedding for a single text."""
        text_hash = self._compute_hash(text)
        if self.cache_embeddings and text_hash in self._cache:
            logger.debug("Cache hit", hash=text_hash[:8])
            return self._cache[text_hash]

        embedding = next(self.embed_batch([text], show_progress=False))

        if self.cache_embeddings:
            self._cache[text_hash] = embedding

        return embedding

    def embed_batch(
        self,
        texts: list[str],
        show_progress: bool = False,
    ) -> Iterator[HybridEmbedding]:
        """
        Generate hybrid embeddings (dense + sparse) for a batch of texts.

        Args:
            texts: List of input texts
            show_progress: Show progress bar during dense encoding

        Yields:
            HybridEmbedding for each text
        """
        if not texts:
            return

        logger.info("Embedding batch", count=len(texts))
        start_time = time.time()

        dense_vectors = self.dense_model.encode(
            texts,
            batch_size=self.batch_size,
            show_progress_bar=show_progress,
            convert_to_numpy=True,
        )
        sparse_embeddings = self.sparse_model.encode_batch(texts)

        total_time = (time.time() - start_time) * 1000
        time_per_text = total_time / len(texts)

        logger.info(
            "Batch embedding complete",
            count=len(texts),
            total_ms=f"{total_time:.1f}",
            per_text_ms=f"{time_per_text:.2f}",
        )

        for text, dense_vec, sparse in zip(texts, dense_vectors, sparse_embeddings):
            text_hash = self._compute_hash(text)
            dense_array = np.asarray(dense_vec, dtype=np.float32)

            dense = DenseEmbedding(
                vector=dense_array,
                model=self.model_name,
                dimension=len(dense_array),
            )

            embedding = HybridEmbedding(
                dense=dense,
                sparse=sparse,
                text_hash=text_hash,
                processing_time_ms=time_per_text,
            )

            if self.cache_embeddings:
                self._cache[text_hash] = embedding

            yield embedding

    def embed_query(self, query: str) -> HybridEmbedding:
        """
        Embed a search query.

        Applies BGE retrieval query instruction prefix for dense encoding while
        computing sparse lexical weights on the clean query text.
        """
        text_hash = self._compute_hash(f"__query__:{query}")
        if self.cache_embeddings and text_hash in self._cache:
            return self._cache[text_hash]

        start_time = time.time()
        if "bge" in self.model_name.lower():
            dense_input = f"Represent this sentence for searching relevant passages: {query}"
        else:
            dense_input = query

        dense_vec = self.dense_model.encode(
            [dense_input],
            batch_size=1,
            show_progress_bar=False,
            convert_to_numpy=True,
        )[0]
        dense_array = np.asarray(dense_vec, dtype=np.float32)
        sparse = self.sparse_model.encode(query)

        embedding = HybridEmbedding(
            dense=DenseEmbedding(
                vector=dense_array,
                model=self.model_name,
                dimension=len(dense_array),
            ),
            sparse=sparse,
            text_hash=text_hash,
            processing_time_ms=(time.time() - start_time) * 1000,
        )

        if self.cache_embeddings:
            self._cache[text_hash] = embedding

        return embedding

    def clear_cache(self):
        """Clear the in-memory embedding cache."""
        self._cache.clear()
        logger.info("Embedding cache cleared")


class EmbeddingPipeline:
    """High-level batch embedding pipeline for document dictionaries."""

    def __init__(
        self,
        text_model: str = DEFAULT_EMBEDDING_MODEL,
        device: str | None = None,
        embedder: HybridEmbedder | None = None,
    ):
        self.text_embedder = embedder or HybridEmbedder(
            model_name=text_model,
            device=device,
        )

    def embed_documents(
        self,
        documents: list[dict],
        text_field: str = "text",
    ) -> Iterator[dict]:
        """Embed a batch of document dicts, attaching dense and sparse vectors."""
        texts = [doc[text_field] for doc in documents]
        embeddings = self.text_embedder.embed_batch(texts)

        for doc, embedding in zip(documents, embeddings):
            doc["dense_vector"] = embedding.dense.to_list()
            doc["sparse_vector"] = embedding.sparse.to_dict()
            doc["embedding_model"] = self.text_embedder.model_name
            yield doc

    def embed_query(self, query: str) -> dict:
        """Embed a search query into dense and sparse representations."""
        embedding = self.text_embedder.embed_query(query)
        return {
            "dense": embedding.dense.to_list(),
            "sparse": embedding.sparse.to_dict(),
        }


def create_embedder(
    model: str = DEFAULT_EMBEDDING_MODEL,
    device: str | None = None,
) -> HybridEmbedder:
    """Create a HybridEmbedder with default settings (BAAI/bge-small-en-v1.5)."""
    return HybridEmbedder(model_name=model, device=device)
