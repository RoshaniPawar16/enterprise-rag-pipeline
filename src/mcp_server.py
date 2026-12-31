"""
Minimal Model Context Protocol (MCP) JSON-RPC 2.0 stdio server for Enterprise RAG.

Exposes two retrieval tools with retrieval-time tenant/role ACL enforcement so
coding and enterprise agents can query indexed documents directly over stdio
without extra dependencies:
  - search_documents(query, top_k=5, mode="hybrid", tenant_id=None, roles=None)
  - list_collections()

Run:
    python -m src.mcp_server
"""

import json
import os
import sys
from typing import Any

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from retriever import HybridRetriever, SearchMode


PROTOCOL_VERSION = "2024-11-05"

TOOLS = [
    {
        "name": "search_documents",
        "description": "Search indexed enterprise documents using hybrid (dense + BM25 RRF), dense, or sparse retrieval with optional tenant/role ACL filters.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "top_k": {"type": "integer", "minimum": 1, "maximum": 20, "default": 5},
                "mode": {"type": "string", "enum": ["hybrid", "dense", "sparse"], "default": "hybrid"},
                "collection": {"type": "string"},
                "tenant_id": {"type": "string"},
                "roles": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["query"],
        },
    },
    {
        "name": "list_collections",
        "description": "List available Qdrant document collections.",
        "inputSchema": {"type": "object", "properties": {}},
    },
]


class RAGMCPServer:
    """Stateless JSON-RPC 2.0 handler wrapping HybridRetriever."""

    def __init__(self, retriever: HybridRetriever | None = None):
        self._retriever = retriever

    @property
    def retriever(self) -> HybridRetriever:
        if self._retriever is None:
            self._retriever = HybridRetriever()
        return self._retriever

    def handle_request(self, request: dict[str, Any]) -> dict[str, Any] | None:
        req_id = request.get("id")
        method = request.get("method", "")
        params = request.get("params") or {}

        # Notifications have no id and expect no response
        if req_id is None and method.startswith("notifications/"):
            return None

        try:
            if method == "initialize":
                result = {
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "enterprise-rag-mcp", "version": "1.0.0"},
                }
            elif method == "tools/list":
                result = {"tools": TOOLS}
            elif method == "tools/call":
                result = self._call_tool(params.get("name", ""), params.get("arguments") or {})
            else:
                return self._error(req_id, -32601, f"Method not found: {method}")
            return {"jsonrpc": "2.0", "id": req_id, "result": result}
        except Exception as exc:
            return self._error(req_id, -32603, str(exc))

    def _call_tool(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        if name == "list_collections":
            cols = self.retriever.client.get_collections()
            payload = {"collections": [c.name for c in cols.collections]}
            return {"content": [{"type": "text", "text": json.dumps(payload)}]}

        if name == "search_documents":
            query = str(args.get("query", "")).strip()
            if not query:
                raise ValueError("query is required")
            top_k = int(args.get("top_k", 5))
            mode = SearchMode(args.get("mode", "hybrid"))
            acl_filters = HybridRetriever.build_acl_filters(
                tenant_id=args.get("tenant_id"),
                roles=args.get("roles"),
            )
            resp = self.retriever.search(
                query=query,
                top_k=top_k,
                mode=mode,
                collection=args.get("collection"),
                filters=acl_filters,
            )
            payload = {
                "query": resp.query,
                "mode": resp.mode.value,
                "results": [
                    {
                        "id": r.id,
                        "score": round(r.score, 4),
                        "source_file": r.metadata.get("source_file", "unknown"),
                        "page_number": r.metadata.get("page_number"),
                        "text": r.text,
                    }
                    for r in resp.results
                ],
            }
            return {"content": [{"type": "text", "text": json.dumps(payload)}]}

        raise ValueError(f"Unknown tool: {name}")

    @staticmethod
    def _error(req_id: Any, code: int, message: str) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}

    def serve_stdio(self) -> None:
        for raw_line in sys.stdin:
            line = raw_line.strip()
            if not line:
                continue
            try:
                request = json.loads(line)
            except json.JSONDecodeError as exc:
                response = self._error(None, -32700, f"Parse error: {exc}")
            else:
                response = self.handle_request(request)
            if response is not None:
                sys.stdout.write(json.dumps(response) + "\n")
                sys.stdout.flush()


if __name__ == "__main__":
    RAGMCPServer().serve_stdio()
