"""
Document Processing Module for Enterprise RAG Pipeline

Extracts structured text, tables, and metadata from supported formats:
- PDF (via PyMuPDF / fitz)
- DOCX (via python-docx, including paragraphs and tables)
- TXT and MD (UTF-8 plain text / Markdown)
"""

import os
import tempfile
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path

import structlog

logger = structlog.get_logger(__name__)


class DocumentType(Enum):
    """Supported document types."""
    PDF = "pdf"
    DOCX = "docx"
    TXT = "txt"
    MD = "md"
    UNKNOWN = "unknown"


@dataclass
class ExtractedTable:
    """Represents a table extracted from a document."""
    data: list[list[str]]
    page_number: int
    table_index: int
    headers: list[str] | None = None

    def to_markdown(self) -> str:
        """Convert table to Markdown format."""
        if not self.data:
            return ""

        lines = []
        headers = self.headers or self.data[0]
        data_rows = self.data[1:] if not self.headers else self.data

        lines.append("| " + " | ".join(str(h).strip() for h in headers) + " |")
        lines.append("| " + " | ".join("---" for _ in headers) + " |")

        for row in data_rows:
            padded = list(row) + [""] * (len(headers) - len(row))
            lines.append("| " + " | ".join(str(c).strip() for c in padded[:len(headers)]) + " |")

        return "\n".join(lines)


@dataclass
class PageContent:
    """Content extracted from a single page or document unit."""
    page_number: int
    text: str
    tables: list[ExtractedTable] = field(default_factory=list)


@dataclass
class DocumentMetadata:
    """Metadata extracted from a document."""
    filename: str
    file_size: int
    doc_type: DocumentType
    page_count: int
    created_at: str | None = None
    modified_at: str | None = None
    author: str | None = None
    title: str | None = None
    subject: str | None = None
    keywords: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "filename": self.filename,
            "file_size": self.file_size,
            "doc_type": self.doc_type.value,
            "page_count": self.page_count,
            "created_at": self.created_at,
            "modified_at": self.modified_at,
            "author": self.author,
            "title": self.title,
            "subject": self.subject,
            "keywords": self.keywords,
        }


@dataclass
class ProcessedDocument:
    """Complete processed document with all extracted pages and metadata."""
    metadata: DocumentMetadata
    pages: list[PageContent]
    full_text: str
    processing_time: float
    extracted_at: str

    def to_dict(self) -> dict:
        return {
            "metadata": self.metadata.to_dict(),
            "full_text": self.full_text,
            "page_count": len(self.pages),
            "total_tables": sum(len(p.tables) for p in self.pages),
            "processing_time": self.processing_time,
            "extracted_at": self.extracted_at,
        }


class DocumentProcessor(ABC):
    """Abstract base class for document processors."""

    @abstractmethod
    def process(self, file_path: str) -> ProcessedDocument:
        """Process a document from disk and return extracted content."""

    @abstractmethod
    def supports(self, doc_type: DocumentType) -> bool:
        """Return True if this processor handles doc_type."""


class PDFProcessor(DocumentProcessor):
    """Process PDF documents using PyMuPDF (fitz)."""

    def supports(self, doc_type: DocumentType) -> bool:
        return doc_type == DocumentType.PDF

    def process(self, file_path: str) -> ProcessedDocument:
        import pymupdf as fitz

        start_time = time.time()
        logger.info("Processing PDF", path=file_path)

        doc = fitz.open(file_path)
        pages: list[PageContent] = []
        all_text_parts: list[str] = []

        metadata = self._extract_metadata(doc, file_path)

        for page_num in range(len(doc)):
            page = doc[page_num]
            page_content = self._process_page(page, page_num + 1)
            if page_content.text.strip():
                pages.append(page_content)
                all_text_parts.append(page_content.text)

        doc.close()

        processing_time = time.time() - start_time
        full_text = "\n\n".join(all_text_parts)

        logger.info(
            "PDF processing complete",
            path=file_path,
            pages=len(pages),
            chars=len(full_text),
            time=f"{processing_time:.2f}s",
        )

        return ProcessedDocument(
            metadata=metadata,
            pages=pages,
            full_text=full_text,
            processing_time=processing_time,
            extracted_at=datetime.now(timezone.utc).isoformat(),
        )

    @staticmethod
    def _extract_metadata(doc, file_path: str) -> DocumentMetadata:
        meta = doc.metadata or {}
        file_stat = os.stat(file_path)
        keywords_raw = meta.get("keywords") or ""

        return DocumentMetadata(
            filename=Path(file_path).name,
            file_size=file_stat.st_size,
            doc_type=DocumentType.PDF,
            page_count=len(doc),
            created_at=meta.get("creationDate") or None,
            modified_at=meta.get("modDate") or None,
            author=meta.get("author") or None,
            title=meta.get("title") or None,
            subject=meta.get("subject") or None,
            keywords=[k.strip() for k in keywords_raw.split(",") if k.strip()],
        )

    def _process_page(self, page, page_number: int) -> PageContent:
        text = (page.get_text("text") or "").strip()
        tables = self._extract_tables(page, page_number)
        if tables:
            table_blocks = [t.to_markdown() for t in tables if t.to_markdown()]
            if table_blocks:
                parts = [p for p in [text, *table_blocks] if p]
                text = "\n\n".join(parts)
        return PageContent(
            page_number=page_number,
            text=text,
            tables=tables,
        )

    @staticmethod
    def _extract_tables(page, page_number: int) -> list[ExtractedTable]:
        tables: list[ExtractedTable] = []
        try:
            page_tables = page.find_tables()
            for idx, table in enumerate(page_tables):
                extracted = table.extract()
                if extracted:
                    cleaned = [
                        ["" if cell is None else str(cell) for cell in row]
                        for row in extracted
                    ]
                    tables.append(
                        ExtractedTable(
                            data=cleaned,
                            page_number=page_number,
                            table_index=idx,
                        )
                    )
        except Exception as exc:
            logger.debug("PDF table extraction skipped", page=page_number, error=str(exc))
        return tables


class DOCXProcessor(DocumentProcessor):
    """Process DOCX documents using python-docx (paragraphs + tables)."""

    def supports(self, doc_type: DocumentType) -> bool:
        return doc_type == DocumentType.DOCX

    def process(self, file_path: str) -> ProcessedDocument:
        from docx import Document

        start_time = time.time()
        logger.info("Processing DOCX", path=file_path)

        doc = Document(file_path)

        paragraphs = [para.text.strip() for para in doc.paragraphs if para.text.strip()]

        tables: list[ExtractedTable] = []
        table_markdown_blocks: list[str] = []
        for idx, table in enumerate(doc.tables):
            table_data = [
                [cell.text.strip() for cell in row.cells]
                for row in table.rows
            ]
            if table_data:
                extracted = ExtractedTable(
                    data=table_data,
                    page_number=1,
                    table_index=idx,
                )
                tables.append(extracted)
                md = extracted.to_markdown()
                if md:
                    table_markdown_blocks.append(md)

        text_parts = paragraphs + table_markdown_blocks
        full_text = "\n\n".join(text_parts)

        pages = [PageContent(page_number=1, text=full_text, tables=tables)] if full_text.strip() else []
        metadata = self._extract_metadata(doc, file_path)
        processing_time = time.time() - start_time

        return ProcessedDocument(
            metadata=metadata,
            pages=pages,
            full_text=full_text,
            processing_time=processing_time,
            extracted_at=datetime.now(timezone.utc).isoformat(),
        )

    @staticmethod
    def _extract_metadata(doc, file_path: str) -> DocumentMetadata:
        props = doc.core_properties
        file_stat = os.stat(file_path)
        keywords_raw = props.keywords or ""

        return DocumentMetadata(
            filename=Path(file_path).name,
            file_size=file_stat.st_size,
            doc_type=DocumentType.DOCX,
            page_count=1,
            created_at=str(props.created) if props.created else None,
            modified_at=str(props.modified) if props.modified else None,
            author=props.author or None,
            title=props.title or None,
            subject=props.subject or None,
            keywords=[k.strip() for k in keywords_raw.split(",") if k.strip()],
        )


class TextProcessor(DocumentProcessor):
    """Process plain text (.txt) and Markdown (.md) files."""

    def supports(self, doc_type: DocumentType) -> bool:
        return doc_type in (DocumentType.TXT, DocumentType.MD)

    def process(self, file_path: str) -> ProcessedDocument:
        start_time = time.time()
        logger.info("Processing text file", path=file_path)

        with open(file_path, "r", encoding="utf-8", errors="replace") as f:
            full_text = f.read()

        file_stat = os.stat(file_path)
        suffix = Path(file_path).suffix.lower()
        doc_type = DocumentType.MD if suffix == ".md" else DocumentType.TXT

        metadata = DocumentMetadata(
            filename=Path(file_path).name,
            file_size=file_stat.st_size,
            doc_type=doc_type,
            page_count=1,
        )

        pages = [PageContent(page_number=1, text=full_text)] if full_text.strip() else []
        processing_time = time.time() - start_time

        return ProcessedDocument(
            metadata=metadata,
            pages=pages,
            full_text=full_text,
            processing_time=processing_time,
            extracted_at=datetime.now(timezone.utc).isoformat(),
        )


class DocumentProcessorFactory:
    """Registry and factory for document processors."""

    _processors: list[DocumentProcessor] = []

    @classmethod
    def register(cls, processor: DocumentProcessor) -> None:
        cls._processors.append(processor)

    @classmethod
    def get_processor(cls, doc_type: DocumentType) -> DocumentProcessor | None:
        for processor in cls._processors:
            if processor.supports(doc_type):
                return processor
        return None

    @classmethod
    def detect_type(cls, file_path: str) -> DocumentType:
        suffix = Path(file_path).suffix.lower()
        type_map = {
            ".pdf": DocumentType.PDF,
            ".docx": DocumentType.DOCX,
            ".txt": DocumentType.TXT,
            ".md": DocumentType.MD,
        }
        return type_map.get(suffix, DocumentType.UNKNOWN)


# Register default processors
DocumentProcessorFactory.register(PDFProcessor())
DocumentProcessorFactory.register(DOCXProcessor())
DocumentProcessorFactory.register(TextProcessor())


def process_document(file_path: str) -> ProcessedDocument:
    """
    Process a supported document from disk (PDF, DOCX, TXT, MD).

    Raises:
        ValueError: If the file extension is not supported.
    """
    doc_type = DocumentProcessorFactory.detect_type(file_path)
    if doc_type == DocumentType.UNKNOWN:
        raise ValueError(f"Unsupported document type: {file_path}")

    processor = DocumentProcessorFactory.get_processor(doc_type)
    if processor is None:
        raise ValueError(f"No processor available for: {doc_type.value}")

    return processor.process(file_path)


def process_document_bytes(content: bytes, filename: str) -> ProcessedDocument:
    """
    Process raw document bytes (PDF, DOCX, TXT, MD) using the filename extension.

    Writes bytes to a temporary file with the matching suffix, delegates to
    ``process_document``, sets ``metadata.filename`` to the original filename,
    and cleans up the temp file.
    """
    doc_type = DocumentProcessorFactory.detect_type(filename)
    if doc_type == DocumentType.UNKNOWN:
        raise ValueError(f"Unsupported document type: {filename}")

    suffix = Path(filename).suffix.lower()
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(content)
            tmp_path = tmp.name

        processed = process_document(tmp_path)
        processed.metadata.filename = Path(filename).name
        processed.metadata.file_size = len(content)
        return processed
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)
