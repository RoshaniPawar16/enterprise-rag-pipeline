"""
End-to-end FastAPI endpoint tests using in-memory fakes for Qdrant, MinIO, and LLM.

Covers:
- /health
- /upload + /process/{file_id} for PDF, DOCX (with tables), and TXT
- /search in hybrid, dense, and sparse (BM25) modes
- /query with verify=True (faithfulness_score + verified=True) and verify=False
- /collections, /metrics, /feedback, /feedback/summary
- Request validation (422) and error handling (400/404)
"""

import io
import os
import sys

import pymupdf as fitz
import pytest
from docx import Document
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from api import main as api_main
from chunker import SemanticChunker
from embedding_engine import HybridEmbedder
from llm_service import LLMBackend, LLMProvider, RAGService
from retriever import HybridRetriever


class _MockBackend(LLMBackend):
    model = "mock-gpt-test"

    def generate(self, prompt: str, **kwargs) -> str:
        if "Evaluate if the following answer is fully supported" in prompt:
            return '{"score": 0.91, "reasoning": "Grounded in retrieved chunk."}'
        return "According to the handbook, annual leave is 25 days [Source 1]."

    async def agenerate(self, prompt: str, **kwargs) -> str:
        return self.generate(prompt, **kwargs)

    def stream(self, prompt: str, **kwargs):
        yield self.generate(prompt, **kwargs)


def _create_pdf_bytes(text: str) -> bytes:
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), text)
    raw = doc.tobytes()
    doc.close()
    return raw


def _create_docx_bytes(paragraph: str, table_rows: list[list[str]]) -> bytes:
    doc = Document()
    doc.add_paragraph(paragraph)
    table = doc.add_table(rows=len(table_rows), cols=len(table_rows[0]))
    for r_idx, row in enumerate(table_rows):
        for c_idx, val in enumerate(row):
            table.cell(r_idx, c_idx).text = val
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


@pytest.fixture
def api_client(fake_qdrant, fake_minio, fake_dense_model):
    """TestClient wired with real HybridRetriever (BM25 + fake Qdrant), real chunker, and mocked LLM."""
    embedder = HybridEmbedder(dense_model=fake_dense_model)
    retriever = HybridRetriever(
        collection_name="enterprise_docs",
        client=fake_qdrant,
        embedder=embedder,
    )
    rag_service = RAGService(
        provider=LLMProvider.OPENAI,
        model="mock-gpt-test",
        backend=_MockBackend(),
    )

    # Save previous global state
    prev = (
        api_main.services.retriever,
        api_main.services.rag_service,
        api_main.services.minio_client,
        api_main.services.chunker,
        api_main.services._initialized,
    )
    api_main.services.retriever = retriever
    api_main.services.rag_service = rag_service
    api_main.services.minio_client = fake_minio
    api_main.services.chunker = SemanticChunker(chunk_size=120, chunk_overlap=20)
    api_main.services._initialized = True
    api_main.metrics_tracker.reset()
    api_main._feedback_store.clear()

    client = TestClient(api_main.app)
    yield client

    (
        api_main.services.retriever,
        api_main.services.rag_service,
        api_main.services.minio_client,
        api_main.services.chunker,
        api_main.services._initialized,
    ) = prev


class TestHealthAndCollections:
    def test_health_returns_healthy_when_services_ready(self, api_client):
        resp = api_client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "healthy"
        assert data["services"] == {
            "api": "healthy",
            "qdrant": "healthy",
            "storage": "healthy",
            "llm": "healthy",
        }


class TestIngestionEndpoints:
    def test_upload_and_process_pdf_docx_and_txt(self, api_client):
        # 1. TXT
        up_txt = api_client.post(
            "/upload",
            files={"file": ("handbook.txt", b"Annual leave is 25 days per year.", "text/plain")},
        )
        assert up_txt.status_code == 200
        txt_id = up_txt.json()["file_id"]

        proc_txt = api_client.post(f"/process/{txt_id}")
        assert proc_txt.status_code == 200
        assert proc_txt.json()["chunks_created"] >= 1
        assert proc_txt.json()["status"] == "processed"

        # 2. PDF
        pdf_bytes = _create_pdf_bytes("Pension contributions are matched at 6 percent.")
        up_pdf = api_client.post(
            "/upload",
            files={"file": ("benefits.pdf", pdf_bytes, "application/pdf")},
        )
        assert up_pdf.status_code == 200
        proc_pdf = api_client.post(f"/process/{up_pdf.json()['file_id']}")
        assert proc_pdf.status_code == 200
        assert proc_pdf.json()["chunks_created"] >= 1

        # 3. DOCX (paragraphs + table)
        docx_bytes = _create_docx_bytes(
            "Security Policy for Hardware Keys",
            [["Code", "Action"], ["SEC_TOKEN_77", "Rotate every 90 days"]],
        )
        up_docx = api_client.post(
            "/upload",
            files={
                "file": (
                    "security.docx",
                    docx_bytes,
                    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                )
            },
        )
        assert up_docx.status_code == 200
        proc_docx = api_client.post(f"/process/{up_docx.json()['file_id']}")
        assert proc_docx.status_code == 200
        assert proc_docx.json()["chunks_created"] >= 1

        # Verify BM25 sparse search immediately finds the DOCX table token!
        search_resp = api_client.post(
            "/search",
            json={"query": "SEC_TOKEN_77", "top_k": 3, "mode": "sparse"},
        )
        assert search_resp.status_code == 200
        search_data = search_resp.json()
        assert search_data["mode"] == "sparse"
        assert search_data["total_results"] == 1
        assert search_data["results"][0]["source_file"] == "security.docx"
        assert search_data["results"][0]["sparse_score"] > 0

    def test_upload_rejects_unsupported_extension(self, api_client):
        resp = api_client.post(
            "/upload",
            files={"file": ("malware.exe", b"nope", "application/octet-stream")},
        )
        assert resp.status_code == 400

    def test_process_missing_file_returns_404(self, api_client):
        resp = api_client.post("/process/does-not-exist")
        assert resp.status_code == 404

    def test_acl_filters_isolate_tenants_and_roles_and_delete_removes_chunks(self, api_client):
        up_hr = api_client.post(
            "/upload",
            files={"file": ("hr_secret.txt", b"Executive bonus pool is 15 percent.", "text/plain")},
            data={"tenant_id": "acme", "allowed_roles": "hr,exec"},
        )
        assert up_hr.status_code == 200
        hr_id = up_hr.json()["file_id"]
        assert api_client.post(f"/process/{hr_id}").status_code == 200

        up_eng = api_client.post(
            "/upload",
            files={"file": ("eng_doc.txt", b"Build server uses port 9443.", "text/plain")},
            data={"tenant_id": "acme", "allowed_roles": "engineering"},
        )
        eng_id = up_eng.json()["file_id"]
        assert api_client.post(f"/process/{eng_id}").status_code == 200

        # Engineering caller cannot see HR-only chunk in dense or sparse search
        for mode in ("hybrid", "dense", "sparse"):
            blocked = api_client.post(
                "/search",
                json={
                    "query": "Executive bonus pool",
                    "top_k": 5,
                    "mode": mode,
                    "tenant_id": "acme",
                    "roles": ["engineering"],
                },
            )
            assert blocked.status_code == 200
            assert all(r["source_file"] != "hr_secret.txt" for r in blocked.json()["results"])

        # HR caller CAN retrieve HR chunk
        allowed = api_client.post(
            "/search",
            json={
                "query": "Executive bonus pool",
                "top_k": 5,
                "mode": "hybrid",
                "tenant_id": "acme",
                "roles": ["hr"],
            },
        )
        assert allowed.status_code == 200
        assert any(r["source_file"] == "hr_secret.txt" for r in allowed.json()["results"])

        # Delete removes chunks from both Qdrant and BM25
        del_resp = api_client.delete(f"/documents/{hr_id}")
        assert del_resp.status_code == 200
        assert del_resp.json()["chunks_removed"] >= 1
        assert del_resp.json()["objects_removed"] == 1

        after_del = api_client.post(
            "/search",
            json={"query": "Executive bonus pool", "top_k": 5, "mode": "sparse", "tenant_id": "acme", "roles": ["hr"]},
        )
        assert after_del.json()["results"] == []


class TestQueryVerifyAndMetrics:
    def test_query_wires_verify_flag_and_updates_metrics(self, api_client):
        # Index a sample document first
        up = api_client.post(
            "/upload",
            files={"file": ("leave.txt", b"Full-time staff receive 25 days of annual leave.", "text/plain")},
        )
        api_client.post(f"/process/{up.json()['file_id']}")

        # Query with verify=True
        resp_verified = api_client.post(
            "/query",
            json={"query": "What is the annual leave policy?", "top_k": 3, "verify": True},
        )
        assert resp_verified.status_code == 200
        v_data = resp_verified.json()
        assert v_data["verified"] is True
        assert v_data["faithfulness_score"] == pytest.approx(0.91)
        assert len(v_data["citations"]) == 1
        assert len(v_data["sources"]) == 1
        assert v_data["sources"][0]["rrf_score"] is not None

        # Query with verify=False
        resp_unverified = api_client.post(
            "/query",
            json={"query": "What is the annual leave policy?", "top_k": 3, "verify": False},
        )
        assert resp_unverified.status_code == 200
        u_data = resp_unverified.json()
        assert u_data["verified"] is False
        assert u_data["faithfulness_score"] is None

        # Live /metrics endpoint reflects both queries and collection chunks
        metrics_resp = api_client.get("/metrics")
        assert metrics_resp.status_code == 200
        metrics = metrics_resp.json()
        assert metrics["queries_total"] == 2
        assert metrics["total_chunks"] >= 1
        assert metrics["avg_faithfulness_score"] == pytest.approx(0.91)
        assert metrics["embedding_model"] == "BAAI/bge-small-en-v1.5"

        # Prometheus exposition endpoint reflects same counters and histograms
        prom_resp = api_client.get("/metrics/prometheus")
        assert prom_resp.status_code == 200
        assert "text/plain" in prom_resp.headers["content-type"]
        body = prom_resp.text
        assert "rag_queries_total 2" in body
        assert "rag_ingestions_total 1" in body
        assert "rag_query_duration_seconds_count 2" in body
        assert "rag_faithfulness_score_avg 0.91" in body

    def test_feedback_roundtrip(self, api_client):
        post_resp = api_client.post(
            "/feedback",
            json={"query_id": "q-1", "rating": 5, "helpful": True, "comment": "Accurate"},
        )
        assert post_resp.status_code == 200
        assert post_resp.json()["status"] == "recorded"

        summary = api_client.get("/feedback/summary").json()
        assert summary["total"] == 1
        assert summary["avg_rating"] == 5.0
        assert summary["helpful_pct"] == 100.0


class TestRequestValidation:
    def test_validation_errors(self, api_client):
        assert api_client.post("/search", json={}).status_code == 422
        assert api_client.post("/search", json={"query": "x", "top_k": 100}).status_code == 422
        assert api_client.post("/search", json={"query": "x", "mode": "multimodal"}).status_code == 422
        assert api_client.post("/query", json={}).status_code == 422
        assert api_client.post("/query", json={"query": "x", "temperature": 2.0}).status_code == 422
        assert api_client.post("/upload").status_code == 422
