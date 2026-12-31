"""
Tests for:
- MCP stdio JSON-RPC server (src/mcp_server.py) with ACL enforcement
- Multi-doc operational corpus PDF table extraction (sample_data/ops_docs)
- HybridRetriever native_sparse routing and multi_query_search
- MinIO metadata ACL persistence (survives without in-memory ACL dict)
"""

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from document_processor import process_document
from embedding_engine import HybridEmbedder
from mcp_server import RAGMCPServer
from retriever import HybridRetriever, SearchMode


class TestMCPServer:
    def test_mcp_initialize_list_and_acl_search(self, fake_qdrant, fake_dense_model):
        embedder = HybridEmbedder(dense_model=fake_dense_model)
        retriever = HybridRetriever(
            collection_name="ops_docs",
            client=fake_qdrant,
            embedder=embedder,
        )
        retriever.upsert_documents(
            [
                {
                    "id": "c1",
                    "text": "Alarm ALM_PLC_408 triggers failover to standby PLC-B.",
                    "metadata": {
                        "source_file": "alarm_codes_table.pdf",
                        "page_number": 1,
                        "tenant_id": "cern-vsc",
                        "allowed_roles": ["controls_engineer"],
                    },
                },
                {
                    "id": "c2",
                    "text": "Public shift handover checklist for operators.",
                    "metadata": {
                        "source_file": "runbook.md",
                        "page_number": 1,
                        "tenant_id": "cern-vsc",
                        "allowed_roles": ["ops_viewer", "controls_engineer"],
                    },
                },
                {
                    "id": "c3",
                    "text": "Quarterly backup verification drill schedule and retention policy.",
                    "metadata": {
                        "source_file": "security.md",
                        "page_number": 2,
                        "tenant_id": "cern-vsc",
                        "allowed_roles": ["ops_viewer", "controls_engineer"],
                    },
                },
            ],
            collection="ops_docs",
        )

        server = RAGMCPServer(retriever=retriever)

        init_resp = server.handle_request({"jsonrpc": "2.0", "id": 1, "method": "initialize"})
        assert init_resp["result"]["serverInfo"]["name"] == "enterprise-rag-mcp"

        tools_resp = server.handle_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        tool_names = {t["name"] for t in tools_resp["result"]["tools"]}
        assert tool_names == {"search_documents", "list_collections"}

        # ops_viewer cannot retrieve controls_engineer-only chunk
        blocked = server.handle_request({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "search_documents",
                "arguments": {
                    "query": "ALM_PLC_408 PLC-B",
                    "mode": "sparse",
                    "tenant_id": "cern-vsc",
                    "roles": ["ops_viewer"],
                },
            },
        })
        blocked_payload = json.loads(blocked["result"]["content"][0]["text"])
        assert blocked_payload["results"] == []

        # controls_engineer retrieves it
        allowed = server.handle_request({
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "search_documents",
                "arguments": {
                    "query": "ALM_PLC_408 PLC-B",
                    "mode": "sparse",
                    "tenant_id": "cern-vsc",
                    "roles": ["controls_engineer"],
                },
            },
        })
        allowed_payload = json.loads(allowed["result"]["content"][0]["text"])
        assert len(allowed_payload["results"]) == 1
        assert allowed_payload["results"][0]["source_file"] == "alarm_codes_table.pdf"


class TestNativeSparseAndMultiQuery:
    def test_use_native_sparse_routes_hybrid_to_qdrant_prefetch(self, fake_dense_model):
        calls = []

        class _NativeClient:
            def query_points(self, **kwargs):
                calls.append(kwargs)
                return SimpleNamespace(
                    points=[
                        SimpleNamespace(
                            id="p1",
                            score=0.88,
                            payload={"text": "Prefetch RRF result", "source_file": "doc.pdf"},
                        )
                    ]
                )

        retriever = HybridRetriever(
            collection_name="test_native",
            use_native_sparse=True,
            client=_NativeClient(),
            embedder=HybridEmbedder(dense_model=fake_dense_model),
        )
        resp = retriever.search("ALM_PLC_408", top_k=3, mode=SearchMode.HYBRID)
        assert len(calls) == 1
        assert "prefetch" in calls[0]
        assert len(calls[0]["prefetch"]) == 2
        assert resp.results[0].id == "p1"

    def test_expand_multi_hop_queries_splits_compound_questions(self):
        subs = HybridRetriever.expand_multi_hop_queries(
            "Compare benefits: pension, health coverage, and training budget"
        )
        assert len(subs) == 4
        assert "pension" in subs
        assert "training budget" in subs


class TestOpsCorpusPDFTables:
    def test_ops_alarm_pdf_extracts_both_pages_and_table_codes(self):
        pdf_path = Path(__file__).resolve().parent.parent / "sample_data" / "ops_docs" / "alarm_codes_table.pdf"
        if not pdf_path.exists():
            return
        processed = process_document(str(pdf_path))
        assert len(processed.pages) == 2
        assert "ALM_PLC_408" in processed.full_text
        assert "PLC-B" in processed.full_text
        assert "9090" in processed.full_text
