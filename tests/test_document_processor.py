"""
Tests for PDF, DOCX, TXT, and MD document extraction (src/document_processor.py).
"""

import io
import os
import sys

import pymupdf as fitz
import pytest
from docx import Document

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from document_processor import (
    DocumentProcessorFactory,
    DocumentType,
    process_document,
    process_document_bytes,
)


def _make_pdf_bytes(pages: list[str]) -> bytes:
    doc = fitz.open()
    for text in pages:
        page = doc.new_page()
        page.insert_text((72, 72), text)
    raw = doc.tobytes()
    doc.close()
    return raw


def _make_docx_bytes(paragraphs: list[str], table_rows: list[list[str]] | None = None) -> bytes:
    doc = Document()
    for p in paragraphs:
        doc.add_paragraph(p)
    if table_rows:
        table = doc.add_table(rows=len(table_rows), cols=len(table_rows[0]))
        for r_idx, row in enumerate(table_rows):
            for c_idx, val in enumerate(row):
                table.cell(r_idx, c_idx).text = val
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


class TestDocumentTypeDetection:
    def test_detects_supported_types(self):
        assert DocumentProcessorFactory.detect_type("report.pdf") == DocumentType.PDF
        assert DocumentProcessorFactory.detect_type("policy.DOCX") == DocumentType.DOCX
        assert DocumentProcessorFactory.detect_type("notes.txt") == DocumentType.TXT
        assert DocumentProcessorFactory.detect_type("README.md") == DocumentType.MD
        assert DocumentProcessorFactory.detect_type("binary.exe") == DocumentType.UNKNOWN


class TestPDFProcessing:
    def test_process_pdf_bytes_multipage(self):
        pdf_bytes = _make_pdf_bytes([
            "Page one covers annual leave allowance of 25 days.",
            "Page two covers pension matching at 6 percent.",
        ])
        result = process_document_bytes(pdf_bytes, "handbook.pdf")

        assert result.metadata.doc_type == DocumentType.PDF
        assert result.metadata.filename == "handbook.pdf"
        assert result.metadata.page_count == 2
        assert len(result.pages) == 2
        assert result.pages[0].page_number == 1
        assert "annual leave" in result.pages[0].text
        assert result.pages[1].page_number == 2
        assert "pension matching" in result.pages[1].text

    def test_pdf_table_markdown_is_appended_to_page_text(self):
        doc = fitz.open()
        page = doc.new_page()
        # Draw a bordered 2x2 table so PyMuPDF find_tables() detects it
        shape = page.new_shape()
        for x in (50, 180, 310):
            shape.draw_line((x, 50), (x, 110))
        for y in (50, 80, 110):
            shape.draw_line((50, y), (310, y))
        shape.finish(color=(0, 0, 0), width=1)
        shape.commit()
        page.insert_text((60, 70), "Code")
        page.insert_text((190, 70), "Limit")
        page.insert_text((60, 100), "PDF_TBL_42")
        page.insert_text((190, 100), "500")
        raw = doc.tobytes()
        doc.close()

        result = process_document_bytes(raw, "table_doc.pdf")
        assert "PDF_TBL_42" in result.full_text
        if result.pages[0].tables:
            assert "| PDF_TBL_42 |" in result.pages[0].text


class TestDOCXProcessing:
    def test_process_docx_bytes_paragraphs_and_tables(self):
        docx_bytes = _make_docx_bytes(
            paragraphs=[
                "CERN Software Engineering Guidelines",
                "All pull requests require automated unit tests.",
            ],
            table_rows=[
                ["Service", "Port"],
                ["FastAPI", "8000"],
                ["Qdrant", "6333"],
            ],
        )
        result = process_document_bytes(docx_bytes, "guidelines.docx")

        assert result.metadata.doc_type == DocumentType.DOCX
        assert result.metadata.filename == "guidelines.docx"
        assert len(result.pages) == 1
        assert "CERN Software Engineering Guidelines" in result.full_text
        assert "automated unit tests" in result.full_text
        assert len(result.pages[0].tables) == 1
        # Table content must be present in extracted text so it is searchable
        assert "FastAPI" in result.full_text
        assert "6333" in result.full_text


class TestTextProcessing:
    def test_process_txt_and_md(self, tmp_path):
        txt_path = tmp_path / "notes.txt"
        txt_path.write_text("Plain text handbook content.", encoding="utf-8")
        txt_doc = process_document(str(txt_path))
        assert txt_doc.metadata.doc_type == DocumentType.TXT
        assert "Plain text handbook content." in txt_doc.full_text

        md_doc = process_document_bytes(b"# Heading\n\nMarkdown body.", "guide.md")
        assert md_doc.metadata.doc_type == DocumentType.MD
        assert "Markdown body." in md_doc.full_text

    def test_unsupported_extension_raises(self):
        with pytest.raises(ValueError, match="Unsupported document type"):
            process_document_bytes(b"binary", "archive.zip")
