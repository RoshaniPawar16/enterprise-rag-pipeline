"""
Re-ranking Module for Enterprise RAG Pipeline

Implements two-stage retrieval:
1. Vector/hybrid search returns broad candidates (e.g., top 20)
2. Reranker selects the best results (e.g., top 5)

Supported rerankers:
- Cohere Rerank API (rerank-english-v3.0)
- Jina Reranker API (jina-reranker-v2-base-multilingual)

Usage:
    reranker = CohereReranker()
    results = reranker.rerank(query="What is the leave policy?", documents=[...], top_k=5)
"""

import os
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass

import structlog

logger = structlog.get_logger(__name__)


@dataclass
class RerankedResult:
    """A single reranked document with score."""
    text: str
    index: int
    relevance_score: float


class BaseReranker(ABC):
    """Abstract base for rerankers."""

    @abstractmethod
    def rerank(
        self,
        query: str,
        documents: list[str],
        top_k: int = 5,
    ) -> list[str]:
        """
        Rerank documents by relevance to query.

        Returns the top_k documents in relevance order.
        """
        pass

    @abstractmethod
    def rerank_with_scores(
        self,
        query: str,
        documents: list[str],
        top_k: int = 5,
    ) -> list[RerankedResult]:
        """Rerank and return results with scores."""
        pass


class CohereReranker(BaseReranker):
    """
    Cohere Rerank API integration.

    Uses rerank-english-v3.0 for high-quality English reranking.
    """

    def __init__(
        self,
        api_key: str | None = None,
        model: str = "rerank-english-v3.0",
    ):
        self.api_key = api_key or os.getenv("COHERE_API_KEY")
        self.model = model

        if not self.api_key:
            raise ValueError(
                "Cohere API key required. Set COHERE_API_KEY environment variable."
            )

        import cohere
        self.client = cohere.Client(self.api_key)

        logger.info("CohereReranker initialized", model=model)

    def rerank(
        self,
        query: str,
        documents: list[str],
        top_k: int = 5,
    ) -> list[str]:
        """Rerank and return top_k document texts."""
        results = self.rerank_with_scores(query, documents, top_k)
        return [r.text for r in results]

    def rerank_with_scores(
        self,
        query: str,
        documents: list[str],
        top_k: int = 5,
    ) -> list[RerankedResult]:
        """Rerank with relevance scores."""
        if not documents:
            return []

        start = time.time()

        response = self.client.rerank(
            model=self.model,
            query=query,
            documents=documents,
            top_n=min(top_k, len(documents)),
        )

        elapsed = (time.time() - start) * 1000

        results = [
            RerankedResult(
                text=documents[r.index],
                index=r.index,
                relevance_score=r.relevance_score,
            )
            for r in response.results
        ]

        logger.info(
            "Cohere rerank complete",
            query=query[:50],
            input_docs=len(documents),
            output_docs=len(results),
            time_ms=f"{elapsed:.1f}",
            top_score=f"{results[0].relevance_score:.4f}" if results else "N/A",
        )

        return results


class JinaReranker(BaseReranker):
    """
    Jina Reranker API integration.

    Uses jina-reranker-v2-base-multilingual for multilingual support.
    """

    def __init__(
        self,
        api_key: str | None = None,
        model: str = "jina-reranker-v2-base-multilingual",
    ):
        self.api_key = api_key or os.getenv("JINA_API_KEY")
        self.model = model

        if not self.api_key:
            raise ValueError(
                "Jina API key required. Set JINA_API_KEY environment variable."
            )

        logger.info("JinaReranker initialized", model=model)

    def rerank(
        self,
        query: str,
        documents: list[str],
        top_k: int = 5,
    ) -> list[str]:
        """Rerank and return top_k document texts."""
        results = self.rerank_with_scores(query, documents, top_k)
        return [r.text for r in results]

    def rerank_with_scores(
        self,
        query: str,
        documents: list[str],
        top_k: int = 5,
    ) -> list[RerankedResult]:
        """Rerank with relevance scores using Jina API."""
        if not documents:
            return []

        import httpx

        start = time.time()

        response = httpx.post(
            "https://api.jina.ai/v1/rerank",
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": self.model,
                "query": query,
                "documents": documents,
                "top_n": min(top_k, len(documents)),
            },
            timeout=30.0,
        )
        response.raise_for_status()

        elapsed = (time.time() - start) * 1000
        data = response.json()

        results = [
            RerankedResult(
                text=documents[r["index"]],
                index=r["index"],
                relevance_score=r["relevance_score"],
            )
            for r in data.get("results", [])
        ]

        logger.info(
            "Jina rerank complete",
            query=query[:50],
            input_docs=len(documents),
            output_docs=len(results),
            time_ms=f"{elapsed:.1f}",
        )

        return results


class LocalCrossEncoderReranker(BaseReranker):
    """
    Local cross-encoder reranker via HuggingFace transformers (no external API key).

    Defaults to ``cross-encoder/ms-marco-MiniLM-L-6-v2`` (~90 MB) and runs on
    MPS, CUDA, or CPU.
    """

    def __init__(
        self,
        model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        device: str | None = None,
    ):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.model_name = model
        self.device = device or (
            "mps" if torch.backends.mps.is_available()
            else "cuda" if torch.cuda.is_available()
            else "cpu"
        )
        self.tokenizer = AutoTokenizer.from_pretrained(model)
        self.model = AutoModelForSequenceClassification.from_pretrained(model).to(self.device).eval()
        logger.info("LocalCrossEncoderReranker initialized", model=model, device=self.device)

    def rerank(
        self,
        query: str,
        documents: list[str],
        top_k: int = 5,
    ) -> list[str]:
        results = self.rerank_with_scores(query, documents, top_k)
        return [r.text for r in results]

    def rerank_with_scores(
        self,
        query: str,
        documents: list[str],
        top_k: int = 5,
    ) -> list[RerankedResult]:
        if not documents:
            return []

        start = time.time()
        pairs = [(query, doc) for doc in documents]
        with self.torch.inference_mode():
            encoded = self.tokenizer(
                pairs,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            ).to(self.device)
            logits = self.model(**encoded).logits.squeeze(-1)
            scores = logits.detach().cpu().tolist()
            if isinstance(scores, float):
                scores = [scores]

        ranked = sorted(enumerate(scores), key=lambda item: item[1], reverse=True)[: min(top_k, len(documents))]
        elapsed = (time.time() - start) * 1000
        results = [
            RerankedResult(
                text=documents[idx],
                index=idx,
                relevance_score=float(score),
            )
            for idx, score in ranked
        ]
        logger.info(
            "Local cross-encoder rerank complete",
            query=query[:50],
            input_docs=len(documents),
            output_docs=len(results),
            time_ms=f"{elapsed:.1f}",
        )
        return results


def create_reranker(provider: str = "cohere", **kwargs) -> BaseReranker:
    """
    Factory function to create a reranker.

    Args:
        provider: "cohere", "jina", or "local"

    Returns:
        Configured reranker instance
    """
    if provider == "cohere":
        return CohereReranker(**kwargs)
    elif provider == "jina":
        return JinaReranker(**kwargs)
    elif provider == "local":
        return LocalCrossEncoderReranker(**kwargs)
    else:
        raise ValueError(f"Unknown reranker provider: {provider}. Use 'cohere', 'jina', or 'local'.")
