"""
Tests for embedding engine (dense + sparse lexical vectors).

Fast unit tests run offline using FakeDenseModel.
Slow integration tests that download BAAI/bge-small-en-v1.5 are marked @pytest.mark.slow.
"""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from embedding_engine import (
    DEFAULT_EMBEDDING_MODEL,
    DenseEmbedding,
    HybridEmbedder,
    HybridEmbedding,
    SparseEmbedding,
    SparseVectorizer,
)


class TestEmbeddingDataclasses:
    def test_dense_to_list(self):
        emb = DenseEmbedding(vector=np.array([0.1, 0.2, 0.3]), model="test", dimension=3)
        assert emb.to_list() == pytest.approx([0.1, 0.2, 0.3])

    def test_sparse_to_dict(self):
        emb = SparseEmbedding(indices=[1, 7], values=[1.0, 1.5], model="bm25-tf")
        assert emb.to_dict() == {"indices": [1, 7], "values": [1.0, 1.5]}


class TestSparseVectorizer:
    def test_produces_deterministic_nonzero_sparse_vector(self):
        vec = SparseVectorizer(vocab_size=10_000)
        s1 = vec.encode("Annual leave policy for UK employees")
        s2 = vec.encode("Annual leave policy for UK employees")

        assert len(s1.indices) > 0
        assert s1.indices == s2.indices
        assert s1.values == s2.values
        assert all(v > 0 for v in s1.values)

    def test_empty_text_returns_empty_sparse_vector(self):
        vec = SparseVectorizer()
        s = vec.encode("   !!!   ")
        assert s.indices == []
        assert s.values == []

    def test_tf_saturation_weights_repeated_terms_higher(self):
        vec = SparseVectorizer(vocab_size=100_000)
        single = vec.encode("pension")
        repeated = vec.encode("pension pension pension pension")
        assert repeated.indices == single.indices
        assert repeated.values[0] > single.values[0]


class TestHybridEmbedderOffline:
    def test_embed_and_batch_produce_both_dense_and_sparse(self, fake_dense_model, sample_texts):
        embedder = HybridEmbedder(
            model_name=DEFAULT_EMBEDDING_MODEL,
            dense_model=fake_dense_model,
        )
        assert embedder.sparse_model is not None

        results = list(embedder.embed_batch(sample_texts))
        assert len(results) == len(sample_texts)
        for item in results:
            assert isinstance(item, HybridEmbedding)
            assert item.dense.dimension == 8
            assert len(item.sparse.indices) > 0
            assert len(item.sparse.values) == len(item.sparse.indices)

    def test_embed_query_prefixes_bge_dense_but_not_sparse(self, fake_dense_model):
        embedder = HybridEmbedder(
            model_name=DEFAULT_EMBEDDING_MODEL,
            dense_model=fake_dense_model,
        )
        result = embedder.embed_query("annual leave")

        assert fake_dense_model.last_inputs[0].startswith(
            "Represent this sentence for searching relevant passages:"
        )
        # Sparse vector must match clean query tokens only (2 tokens -> <=2 indices)
        assert 1 <= len(result.sparse.indices) <= 2

    def test_cache_hit_and_clear(self, fake_dense_model):
        embedder = HybridEmbedder(
            model_name=DEFAULT_EMBEDDING_MODEL,
            dense_model=fake_dense_model,
            cache_embeddings=True,
        )
        e1 = embedder.embed("cached text")
        e2 = embedder.embed("cached text")
        assert e1 is e2

        embedder.clear_cache()
        e3 = embedder.embed("cached text")
        assert e3 is not e1


@pytest.mark.slow
class TestHybridEmbedderIntegration:
    """Integration test using real BAAI/bge-small-en-v1.5 (requires model download)."""

    def test_real_bge_small_embeddings(self):
        embedder = HybridEmbedder(model_name="BAAI/bge-small-en-v1.5")
        e1 = embedder.embed("Machine learning is a subset of AI.").dense.vector
        e2 = embedder.embed("ML is part of artificial intelligence.").dense.vector
        e3 = embedder.embed("The weather forecast predicts rain tomorrow.").dense.vector

        assert len(e1) == 384
        sim_close = np.dot(e1, e2) / (np.linalg.norm(e1) * np.linalg.norm(e2))
        sim_far = np.dot(e1, e3) / (np.linalg.norm(e1) * np.linalg.norm(e3))
        assert sim_close > sim_far
