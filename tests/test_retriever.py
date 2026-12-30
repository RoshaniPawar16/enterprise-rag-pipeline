"""
Tests for HybridRetriever: real BM25 (rank-bm25) sparse search + dense + RRF fusion.
"""

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from embedding_engine import HybridEmbedder
from retriever import HybridRetriever, SearchMode, SearchResult


@pytest.fixture
def retriever(fake_qdrant, fake_dense_model):
    embedder = HybridEmbedder(dense_model=fake_dense_model)
    r = HybridRetriever(
        collection_name="test_docs",
        dense_weight=0.6,
        sparse_weight=0.4,
        client=fake_qdrant,
        embedder=embedder,
    )
    docs = [
        {
            "id": "doc-leave",
            "text": "Employees receive 25 days of paid annual leave per calendar year.",
            "metadata": {"source_file": "handbook.txt", "page_number": 1, "department": "hr"},
        },
        {
            "id": "doc-mfa",
            "text": "Error code ERR_MFA_9042 occurs when hardware security token rotation expires.",
            "metadata": {"source_file": "security.pdf", "page_number": 4, "department": "it"},
        },
        {
            "id": "doc-pension",
            "text": "Company pension scheme matches up to 6 percent of base salary.",
            "metadata": {"source_file": "benefits.docx", "page_number": 1, "department": "hr"},
        },
        {
            "id": "doc-office",
            "text": "Our European offices operate in Geneva, London, and Aberdeen.",
            "metadata": {"source_file": "handbook.txt", "page_number": 3, "department": "ops"},
        },
    ]
    r.upsert_documents(docs, collection="test_docs")
    return r


class TestBM25SparseSearch:
    def test_bm25_finds_exact_rare_identifier(self, retriever):
        response = retriever.search(
            query="ERR_MFA_9042 hardware token",
            top_k=3,
            mode=SearchMode.SPARSE,
        )
        assert response.mode == SearchMode.SPARSE
        assert response.dense_count == 0
        assert response.sparse_count >= 1
        assert response.results[0].id == "doc-mfa"
        assert response.results[0].sparse_score is not None
        assert response.results[0].sparse_score > 0
        assert response.results[0].dense_score is None

    def test_bm25_does_not_fallback_to_dense_when_no_terms_match(self, retriever):
        response = retriever.search(
            query="zzzznonexistenttokenxyz",
            top_k=5,
            mode=SearchMode.SPARSE,
        )
        assert response.results == []
        assert response.sparse_count == 0

    def test_bm25_applies_metadata_filters(self, retriever):
        response = retriever.search(
            query="annual leave offices",
            top_k=5,
            mode=SearchMode.SPARSE,
            filters={"department": "ops"},
        )
        assert len(response.results) == 1
        assert response.results[0].id == "doc-office"

        range_response = retriever.search(
            query="annual leave offices",
            top_k=5,
            mode=SearchMode.SPARSE,
            filters={"page_number": {"gte": 2}},
        )
        assert [r.id for r in range_response.results] == ["doc-office"]

    def test_bm25_hydrates_lazily_from_qdrant_scroll(self, fake_qdrant, fake_dense_model, retriever):
        # Fresh retriever pointing at already-populated fake Qdrant (empty in-memory BM25 cache)
        fresh = HybridRetriever(
            collection_name="test_docs",
            client=fake_qdrant,
            embedder=HybridEmbedder(dense_model=fake_dense_model),
        )
        response = fresh.search(query="ERR_MFA_9042", top_k=3, mode=SearchMode.SPARSE)
        assert len(response.results) == 1
        assert response.results[0].id == "doc-mfa"


class TestReciprocalRankFusion:
    def test_rrf_fuses_distinct_rankings_and_preserves_both_scores(self, retriever):
        dense = [
            SearchResult(id="A", text="Doc A", score=0.95, dense_score=0.95),
            SearchResult(id="B", text="Doc B", score=0.80, dense_score=0.80),
        ]
        sparse = [
            SearchResult(id="B", text="Doc B", score=4.20, sparse_score=4.20),
            SearchResult(id="C", text="Doc C", score=3.10, sparse_score=3.10),
        ]

        fused = retriever._reciprocal_rank_fusion(dense, sparse)
        ids = [r.id for r in fused]

        # Doc B appears in BOTH dense (#2) and sparse (#1), outscoring single-list docs
        assert ids[0] == "B"
        assert set(ids) == {"A", "B", "C"}

        doc_b = fused[0]
        assert doc_b.dense_score == pytest.approx(0.80)
        assert doc_b.sparse_score == pytest.approx(4.20)
        expected_b = 0.6 / (60 + 2) + 0.4 / (60 + 1)
        assert doc_b.rrf_score == pytest.approx(expected_b)
        assert doc_b.score == pytest.approx(expected_b)

        doc_c = next(r for r in fused if r.id == "C")
        assert doc_c.dense_score is None
        assert doc_c.sparse_score == pytest.approx(3.10)

    def test_hybrid_search_executes_both_dense_and_bm25(self, retriever):
        response = retriever.search(
            query="ERR_MFA_9042 token rotation",
            top_k=3,
            mode=SearchMode.HYBRID,
        )
        assert response.mode == SearchMode.HYBRID
        assert response.dense_count > 0
        assert response.sparse_count > 0
        top = response.results[0]
        assert top.rrf_score is not None
        assert top.dense_score is not None
        assert any(r.sparse_score is not None for r in response.results)
