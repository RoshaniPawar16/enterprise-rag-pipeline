"""
Tests for SemanticChunker (the chunker used directly by the API /process endpoint).
"""

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from chunker import (
    Chunk,
    ChunkMetadata,
    ChunkerFactory,
    ChunkingStrategy,
    SemanticChunker,
    advanced_semantic_chunking,
)


class TestSemanticChunker:
    def test_initialization_and_validation(self):
        chunker = SemanticChunker(chunk_size=100, chunk_overlap=20)
        assert chunker.chunk_size == 100
        assert chunker.chunk_overlap == 20
        assert chunker.strategy == ChunkingStrategy.SEMANTIC

        with pytest.raises(ValueError):
            SemanticChunker(chunk_size=0)
        with pytest.raises(ValueError):
            SemanticChunker(chunk_size=50, chunk_overlap=50)
        with pytest.raises(ValueError):
            SemanticChunker(chunk_size=50, chunk_overlap=-1)

    def test_chunk_empty_and_whitespace_text(self):
        chunker = SemanticChunker(chunk_size=50, chunk_overlap=10)
        assert chunker.chunk("") == []
        assert chunker.chunk("   \n\t  ") == []

    def test_chunk_short_text_single_chunk(self):
        chunker = SemanticChunker(chunk_size=50, chunk_overlap=10)
        text = "Employees receive 25 days of paid annual leave."
        chunks = chunker.chunk(text, source_file="handbook.txt", page_number=2)

        assert len(chunks) == 1
        assert isinstance(chunks[0], Chunk)
        assert isinstance(chunks[0].metadata, ChunkMetadata)
        assert chunks[0].text == text
        assert chunks[0].metadata.source_file == "handbook.txt"
        assert chunks[0].metadata.page_number == 2
        assert chunks[0].metadata.chunk_index == 0
        assert chunks[0].metadata.total_chunks == 1
        assert chunks[0].metadata.token_count == 8

    def test_chunk_long_text_respects_size_and_populates_metadata(self, sample_document_text):
        chunker = SemanticChunker(chunk_size=25, chunk_overlap=5)
        chunks = chunker.chunk(sample_document_text, source_file="policy.md", page_number=1)

        assert len(chunks) >= 3
        for idx, chunk in enumerate(chunks):
            assert chunk.text.strip()
            assert chunk.metadata.chunk_index == idx
            assert chunk.metadata.total_chunks == len(chunks)
            assert chunk.metadata.token_count <= 30  # bounded near chunk_size
            assert 0.5 <= chunk.metadata.importance_score <= 1.0
            assert len(chunk.metadata.chunk_id) == 16

        # Importance scoring detects keywords like "Critical", "summary"
        assert any(c.metadata.importance_score > 0.5 for c in chunks)
        # Headers extracted and linked
        assert any(len(c.metadata.headers) > 0 for c in chunks)

    @pytest.mark.parametrize(
        "strategy",
        [
            ChunkingStrategy.SEMANTIC,
            ChunkingStrategy.RECURSIVE,
            ChunkingStrategy.SENTENCE,
            ChunkingStrategy.PARAGRAPH,
        ],
    )
    def test_all_chunking_strategies_work_offline(self, strategy, sample_document_text):
        chunker = SemanticChunker(chunk_size=20, chunk_overlap=4, strategy=strategy)
        chunks = chunker.chunk(sample_document_text, source_file="test.txt")

        assert len(chunks) >= 2
        combined = " ".join(c.text for c in chunks)
        assert "annual leave" in combined
        assert "hardware-backed" in combined

    def test_chunker_factory_and_helper(self, sample_document_text):
        for preset in ("default", "compact", "recursive", "long-context"):
            c = ChunkerFactory.create(preset)
            assert isinstance(c, SemanticChunker)

        with pytest.raises(ValueError, match="Unknown preset"):
            ChunkerFactory.create("nonexistent")

        dicts = advanced_semantic_chunking(sample_document_text, source_file="doc.txt", preset="compact")
        assert len(dicts) >= 1
        assert "text" in dicts[0] and "metadata" in dicts[0]
        assert dicts[0]["metadata"]["source_file"] == "doc.txt"
