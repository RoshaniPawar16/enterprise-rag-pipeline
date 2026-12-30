"""
Semantic Chunking Module for Enterprise RAG Pipeline

Splits extracted document text into token-bounded chunks while preserving
document structure (headers, paragraphs, sentences) and attaching chunk metadata.

Key Features:
- Offline deterministic token counting by default (optional HuggingFace tokenizer)
- Multiple chunking strategies: semantic (via semchunk), recursive, sentence, paragraph
- Configurable chunk size and overlap
- Metadata enrichment (headers, semantic type, importance score, deterministic ID)
"""

import hashlib
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum

import semchunk
import structlog

logger = structlog.get_logger(__name__)

_WORD_TOKEN_RE = re.compile(r"\S+")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")


class ChunkingStrategy(Enum):
    """Available chunking strategies."""
    SEMANTIC = "semantic"
    RECURSIVE = "recursive"
    SENTENCE = "sentence"
    PARAGRAPH = "paragraph"


@dataclass
class ChunkMetadata:
    """Metadata attached to each text chunk."""
    chunk_id: str
    source_file: str
    page_number: int | None
    chunk_index: int
    total_chunks: int
    token_count: int
    char_count: int
    importance_score: float
    created_at: str
    headers: list[str] = field(default_factory=list)
    semantic_type: str = "text"

    def to_dict(self) -> dict:
        return {
            "chunk_id": self.chunk_id,
            "source_file": self.source_file,
            "page_number": self.page_number,
            "chunk_index": self.chunk_index,
            "total_chunks": self.total_chunks,
            "token_count": self.token_count,
            "char_count": self.char_count,
            "importance_score": self.importance_score,
            "created_at": self.created_at,
            "headers": self.headers,
            "semantic_type": self.semantic_type,
        }


@dataclass
class Chunk:
    """A text chunk paired with its ChunkMetadata."""
    text: str
    metadata: ChunkMetadata

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "metadata": self.metadata.to_dict(),
        }


class SemanticChunker:
    """
    Token-aware text chunker used during document ingestion.

    Uses ``semchunk`` for boundary-preserving semantic chunking by default,
    with deterministic offline token counting unless a HuggingFace
    ``model_name`` is explicitly provided.
    """

    HEADER_PATTERNS = [
        r"^#{1,6}\s+.+$",                                           # Markdown headers
        r"^[A-Z][A-Z\s]{2,}$",                                      # ALL CAPS headers
        r"^\d+\.\s+[A-Z].+$",                                       # Numbered sections
        r"^(?:Chapter|Section|Part)\s+\d+.*$",                      # Document sections
        r"^(?:Abstract|Introduction|Conclusion|Summary|References)$",
    ]

    IMPORTANCE_PATTERNS = [
        (r"\b(?:key|important|critical|essential|significant)\b", 0.2),
        (r"\b(?:conclusion|summary|result|finding)\b", 0.15),
        (r"\b(?:however|therefore|consequently|thus)\b", 0.1),
        (r"\b(?:figure|table|chart|graph)\s+\d+", 0.1),
        (r"\b\d+(?:\.\d+)?%", 0.05),
        (r"£\d+|€\d+|\$\d+", 0.05),
    ]

    def __init__(
        self,
        chunk_size: int = 250,
        chunk_overlap: int = 40,
        strategy: ChunkingStrategy = ChunkingStrategy.SEMANTIC,
        model_name: str | None = None,
    ):
        """
        Initialize the chunker.

        Args:
            chunk_size: Target maximum tokens per chunk (must be > 0)
            chunk_overlap: Token overlap between adjacent chunks (must be >= 0 and < chunk_size)
            strategy: Chunking strategy (semantic, recursive, sentence, paragraph)
            model_name: Optional HuggingFace model name for exact subword tokenization.
                When None (default), uses fast offline whitespace token counting.
        """
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be >= 0 and < chunk_size")

        self.model_name = model_name
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.strategy = strategy
        self.tokenizer = None

        if model_name is not None:
            from transformers import AutoTokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)

        self._chunker = semchunk.chunkerify(
            self._count_tokens,
            chunk_size=chunk_size,
        )

        self._header_regex = [re.compile(p, re.MULTILINE) for p in self.HEADER_PATTERNS]
        self._importance_regex = [
            (re.compile(p, re.IGNORECASE), w) for p, w in self.IMPORTANCE_PATTERNS
        ]

    def _count_tokens(self, text: str) -> int:
        """Count tokens using configured HuggingFace tokenizer or offline word counter."""
        if not text:
            return 0
        if self.tokenizer is not None:
            return len(self.tokenizer.encode(text, add_special_tokens=False))
        return len(_WORD_TOKEN_RE.findall(text))

    def chunk(
        self,
        text: str,
        source_file: str = "unknown",
        page_number: int | None = None,
    ) -> list[Chunk]:
        """
        Split text into Chunk objects with enriched metadata.
        """
        if not text or not text.strip():
            return []

        cleaned = text.strip()
        headers = self._extract_headers(cleaned)

        if self.strategy == ChunkingStrategy.SEMANTIC:
            raw_chunks = self._semantic_chunk(cleaned)
        elif self.strategy == ChunkingStrategy.RECURSIVE:
            raw_chunks = self._recursive_chunk(cleaned)
        elif self.strategy == ChunkingStrategy.SENTENCE:
            raw_chunks = self._sentence_chunk(cleaned)
        else:
            raw_chunks = self._paragraph_chunk(cleaned)

        raw_chunks = [c.strip() for c in raw_chunks if c and c.strip()]
        total_chunks = len(raw_chunks)
        created_at = datetime.now(timezone.utc).isoformat()

        chunks: list[Chunk] = []
        for idx, chunk_text in enumerate(raw_chunks):
            metadata = ChunkMetadata(
                chunk_id=self._generate_chunk_id(source_file, page_number, idx, chunk_text),
                source_file=source_file,
                page_number=page_number,
                chunk_index=idx,
                total_chunks=total_chunks,
                token_count=self._count_tokens(chunk_text),
                char_count=len(chunk_text),
                importance_score=self._calculate_importance(chunk_text),
                created_at=created_at,
                headers=self._find_relevant_headers(cleaned, chunk_text, headers),
                semantic_type=self._detect_semantic_type(chunk_text),
            )
            chunks.append(Chunk(text=chunk_text, metadata=metadata))

        logger.info(
            "Chunking complete",
            source=source_file,
            strategy=self.strategy.value,
            total_chunks=total_chunks,
        )
        return chunks

    def _semantic_chunk(self, text: str) -> list[str]:
        """Use semchunk for semantic boundary-aware splitting with overlap."""
        overlap = self.chunk_overlap if self.chunk_overlap > 0 else None
        return list(self._chunker(text, overlap=overlap))

    def _recursive_chunk(self, text: str) -> list[str]:
        """Pure-Python recursive splitter across paragraph, line, sentence, and word boundaries."""
        separators = ["\n\n", "\n", ". ", " "]
        return self._split_recursive(text, separators)

    def _split_recursive(self, text: str, separators: list[str]) -> list[str]:
        if self._count_tokens(text) <= self.chunk_size:
            return [text]

        if not separators:
            words = text.split()
            step = max(self.chunk_size - self.chunk_overlap, 1)
            return [
                " ".join(words[i : i + self.chunk_size])
                for i in range(0, len(words), step)
            ]

        sep = separators[0]
        parts = [p.strip() for p in text.split(sep) if p.strip()]
        if len(parts) == 1:
            return self._split_recursive(text, separators[1:])

        chunks: list[str] = []
        current: list[str] = []
        current_tokens = 0

        for part in parts:
            part_tokens = self._count_tokens(part)
            if part_tokens > self.chunk_size:
                if current:
                    chunks.append(sep.join(current))
                    current, current_tokens = [], 0
                chunks.extend(self._split_recursive(part, separators[1:]))
                continue

            if current and current_tokens + part_tokens > self.chunk_size:
                chunks.append(sep.join(current))
                overlap_parts: list[str] = []
                overlap_tokens = 0
                for prev in reversed(current):
                    prev_tokens = self._count_tokens(prev)
                    if overlap_tokens + prev_tokens <= self.chunk_overlap:
                        overlap_parts.insert(0, prev)
                        overlap_tokens += prev_tokens
                    else:
                        break
                current = overlap_parts
                current_tokens = overlap_tokens

            current.append(part)
            current_tokens += part_tokens

        if current:
            chunks.append(sep.join(current))

        return chunks

    def _sentence_chunk(self, text: str) -> list[str]:
        """Group sentences up to chunk_size with trailing sentence overlap."""
        sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(text) if s.strip()]
        if not sentences:
            return [text]

        chunks: list[str] = []
        current: list[str] = []
        current_tokens = 0

        for sentence in sentences:
            sent_tokens = self._count_tokens(sentence)
            if current and current_tokens + sent_tokens > self.chunk_size:
                chunks.append(" ".join(current))
                overlap_sents: list[str] = []
                overlap_tokens = 0
                for prev in reversed(current):
                    prev_tokens = self._count_tokens(prev)
                    if overlap_tokens + prev_tokens <= self.chunk_overlap:
                        overlap_sents.insert(0, prev)
                        overlap_tokens += prev_tokens
                    else:
                        break
                current = overlap_sents
                current_tokens = overlap_tokens

            current.append(sentence)
            current_tokens += sent_tokens

        if current:
            chunks.append(" ".join(current))

        return chunks

    def _paragraph_chunk(self, text: str) -> list[str]:
        """Group paragraphs up to chunk_size while keeping paragraph boundaries."""
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
        if not paragraphs:
            return [text]

        chunks: list[str] = []
        current: list[str] = []
        current_tokens = 0

        for para in paragraphs:
            para_tokens = self._count_tokens(para)
            if current and current_tokens + para_tokens > self.chunk_size:
                chunks.append("\n\n".join(current))
                current = []
                current_tokens = 0

            if para_tokens > self.chunk_size:
                chunks.extend(self._semantic_chunk(para))
            else:
                current.append(para)
                current_tokens += para_tokens

        if current:
            chunks.append("\n\n".join(current))

        return chunks

    def _extract_headers(self, text: str) -> list[tuple[int, str]]:
        headers: list[tuple[int, str]] = []
        for regex in self._header_regex:
            for match in regex.finditer(text):
                headers.append((match.start(), match.group().strip()))
        return sorted(headers, key=lambda item: item[0])

    @staticmethod
    def _find_relevant_headers(
        full_text: str,
        chunk_text: str,
        headers: list[tuple[int, str]],
    ) -> list[str]:
        if not headers:
            return []
        chunk_start = full_text.find(chunk_text[:80])
        if chunk_start == -1:
            return []
        relevant = [header for pos, header in headers if pos <= chunk_start]
        return relevant[-3:] if relevant else []

    def _calculate_importance(self, text: str) -> float:
        score = 0.5
        for regex, weight in self._importance_regex:
            if regex.search(text):
                score += weight
        return round(min(1.0, score), 4)

    @staticmethod
    def _detect_semantic_type(text: str) -> str:
        text_lower = text.lower()
        if re.search(r"(?:table|figure|chart)\s+\d+", text_lower):
            return "visual_reference"
        if re.search(r"^\s*\d+\.\s+", text, re.MULTILINE):
            return "list"
        if re.search(r"```|def\s+\w+|class\s+\w+", text):
            return "code"
        if re.search(r"\b(?:conclusion|summary)\b", text_lower):
            return "conclusion"
        if re.search(r"\b(?:introduction|abstract)\b", text_lower):
            return "introduction"
        return "text"

    @staticmethod
    def _generate_chunk_id(
        source: str,
        page_number: int | None,
        index: int,
        text: str,
    ) -> str:
        content = f"{source}:{page_number}:{index}:{text[:100]}"
        return hashlib.sha256(content.encode("utf-8")).hexdigest()[:16]


class ChunkerFactory:
    """Factory for creating SemanticChunker instances from named presets."""

    PRESETS = {
        "default": {
            "chunk_size": 250,
            "chunk_overlap": 40,
            "strategy": ChunkingStrategy.SEMANTIC,
        },
        "compact": {
            "chunk_size": 150,
            "chunk_overlap": 25,
            "strategy": ChunkingStrategy.SEMANTIC,
        },
        "recursive": {
            "chunk_size": 300,
            "chunk_overlap": 50,
            "strategy": ChunkingStrategy.RECURSIVE,
        },
        "long-context": {
            "chunk_size": 512,
            "chunk_overlap": 64,
            "strategy": ChunkingStrategy.SEMANTIC,
        },
    }

    @classmethod
    def create(cls, preset: str = "default", **overrides) -> SemanticChunker:
        if preset not in cls.PRESETS:
            raise ValueError(
                f"Unknown preset: {preset}. Available: {list(cls.PRESETS.keys())}"
            )
        config = {**cls.PRESETS[preset], **overrides}
        return SemanticChunker(**config)


def advanced_semantic_chunking(
    text: str,
    source_file: str = "unknown",
    page_number: int | None = None,
    preset: str = "default",
) -> list[dict]:
    """High-level helper returning chunk dictionaries ready for embedding and indexing."""
    chunker = ChunkerFactory.create(preset)
    chunks = chunker.chunk(text, source_file=source_file, page_number=page_number)
    return [chunk.to_dict() for chunk in chunks]
