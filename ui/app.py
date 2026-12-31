"""
Enterprise RAG Pipeline - Streamlit UI

Web interface featuring:
- Chat-based Q&A with citations and faithfulness verification display
- Source transparency with dense, BM25 sparse, and RRF scores
- Document upload and indexing (PDF, DOCX, TXT, MD)
- Pipeline metrics dashboard backed by FastAPI /metrics
- User feedback collection backed by FastAPI /feedback
"""

import os
import uuid

import httpx
import streamlit as st

# ============================================
# Configuration
# ============================================

RAG_API_URL = os.getenv("RAG_API_URL", "http://localhost:8000")
API_TIMEOUT = 300  # seconds (local Ollama can be slow on CPU)

st.set_page_config(
    page_title="Enterprise RAG Pipeline",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================
# Custom CSS
# ============================================

st.markdown("""
<style>
    .user-message {
        background-color: rgba(30, 136, 229, 0.2);
        padding: 15px;
        border-radius: 10px;
        margin: 10px 0;
        border-left: 4px solid #1976d2;
        color: inherit;
    }
    .assistant-message {
        background-color: rgba(76, 175, 80, 0.15);
        padding: 15px;
        border-radius: 10px;
        margin: 10px 0;
        border-left: 4px solid #4caf50;
        color: inherit;
    }
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

# ============================================
# Session State Initialization
# ============================================

if "messages" not in st.session_state:
    st.session_state.messages = []
if "uploaded_docs" not in st.session_state:
    st.session_state.uploaded_docs = []


def _parse_roles(raw: str) -> list[str] | None:
    roles = [r.strip() for r in raw.split(",") if r.strip()]
    return roles or None


# ============================================
# API Helper Functions
# ============================================

def check_api_health() -> dict:
    """Check the health of the RAG API."""
    try:
        response = httpx.get(f"{RAG_API_URL}/health", timeout=5)
        if response.status_code == 200:
            return response.json()
        return {"status": "degraded", "services": {}}
    except Exception:
        return {"status": "offline", "services": {}}


def get_metrics() -> dict:
    """Fetch live pipeline metrics from GET /metrics."""
    try:
        response = httpx.get(f"{RAG_API_URL}/metrics", timeout=5)
        if response.status_code == 200:
            return response.json()
        return {}
    except Exception:
        return {}


def rag_query(
    query: str,
    top_k: int,
    temperature: float,
    collection: str,
    mode: str,
    verify: bool,
    min_faithfulness: float | None = None,
    use_reranking: bool = False,
    tenant_id: str | None = None,
    roles: list[str] | None = None,
) -> dict:
    """Execute a RAG query via POST /query; fall back to /search on LLM timeout."""
    payload = {
        "query": query,
        "top_k": top_k,
        "temperature": temperature,
        "collection": collection,
        "mode": mode,
        "verify": verify,
        "use_reranking": use_reranking,
    }
    if min_faithfulness is not None and min_faithfulness > 0:
        payload["min_faithfulness"] = min_faithfulness
    if tenant_id:
        payload["tenant_id"] = tenant_id
    if roles:
        payload["roles"] = roles

    try:
        response = httpx.post(
            f"{RAG_API_URL}/query",
            json=payload,
            timeout=API_TIMEOUT,
        )
        if response.status_code == 200:
            return response.json()
        if response.status_code in (500, 503):
            return search_fallback(query, top_k, collection, mode, tenant_id=tenant_id, roles=roles)
        return {"error": f"API error: {response.status_code}"}
    except httpx.TimeoutException:
        return search_fallback(query, top_k, collection, mode, tenant_id=tenant_id, roles=roles)
    except Exception as exc:
        return {"error": str(exc)}


def search_fallback(
    query: str,
    top_k: int,
    collection: str,
    mode: str = "hybrid",
    tenant_id: str | None = None,
    roles: list[str] | None = None,
) -> dict:
    """Fallback to search-only when LLM is unavailable or times out."""
    payload = {"query": query, "top_k": top_k, "collection": collection, "mode": mode}
    if tenant_id:
        payload["tenant_id"] = tenant_id
    if roles:
        payload["roles"] = roles

    try:
        response = httpx.post(
            f"{RAG_API_URL}/search",
            json=payload,
            timeout=60,
        )
        if response.status_code == 200:
            data = response.json()
            results = data.get("results", [])
            if results:
                answer = "**LLM unavailable. Relevant passages from retrieval:**\n\n"
                for i, r in enumerate(results[:3], 1):
                    text = r.get("text", "")[:200]
                    source = r.get("source_file", "Unknown")
                    answer += f"**[{i}] {source}:** {text}...\n\n"
                return {
                    "answer": answer,
                    "sources": results,
                    "citations": [],
                    "model": "search-only",
                    "faithfulness_score": None,
                    "verified": False,
                    "abstained": False,
                    "generation_time_ms": 0,
                    "search_time_ms": data.get("search_time_ms", 0),
                    "total_time_ms": data.get("search_time_ms", 0),
                }
        return {"error": "Search fallback returned no results"}
    except Exception as exc:
        return {"error": f"Fallback failed: {exc}"}


def upload_document(file, tenant_id: str = "", allowed_roles: str = "") -> dict:
    """Upload a document to POST /upload with optional tenant and role ACLs."""
    try:
        files = {"file": (file.name, file.getvalue(), file.type)}
        data = {}
        if tenant_id.strip():
            data["tenant_id"] = tenant_id.strip()
        if allowed_roles.strip():
            data["allowed_roles"] = allowed_roles.strip()
        response = httpx.post(f"{RAG_API_URL}/upload", files=files, data=data or None, timeout=60)
        if response.status_code == 200:
            return response.json()
        return {"error": f"Upload failed: {response.status_code}"}
    except Exception as exc:
        return {"error": str(exc)}


def delete_document_api(file_id: str) -> dict:
    """Delete indexed chunks and raw file via DELETE /documents/{file_id}."""
    try:
        response = httpx.delete(f"{RAG_API_URL}/documents/{file_id}", timeout=30)
        if response.status_code == 200:
            return response.json()
        return {"error": f"Delete failed: {response.status_code}"}
    except Exception as exc:
        return {"error": str(exc)}


def process_document(file_id: str) -> dict:
    """Process an uploaded document via POST /process/{file_id}."""
    try:
        response = httpx.post(f"{RAG_API_URL}/process/{file_id}", timeout=180)
        if response.status_code == 200:
            return response.json()
        return {"error": f"Processing failed: {response.status_code}"}
    except httpx.TimeoutException:
        return {"error": "Processing timed out"}
    except Exception as exc:
        return {"error": str(exc)}


def submit_feedback(query_id: str, helpful: bool, comment: str | None = None) -> dict:
    """Submit feedback to POST /feedback matching FeedbackRequest schema."""
    try:
        response = httpx.post(
            f"{RAG_API_URL}/feedback",
            json={
                "query_id": query_id,
                "rating": 5 if helpful else 1,
                "helpful": helpful,
                "comment": comment,
            },
            timeout=10,
        )
        if response.status_code == 200:
            return response.json()
        return {"error": f"Feedback submission failed ({response.status_code})"}
    except Exception:
        return {"error": "Could not connect to API"}


def get_collections() -> list[str]:
    """Fetch available Qdrant collections from GET /collections."""
    try:
        response = httpx.get(f"{RAG_API_URL}/collections", timeout=5)
        if response.status_code == 200:
            data = response.json()
            names = [c["name"] for c in data.get("collections", [])]
            return names or ["enterprise_docs"]
        return ["enterprise_docs"]
    except Exception:
        return ["enterprise_docs"]


# ============================================
# UI Components
# ============================================

def render_source_card(source: dict, index: int):
    """Render a retrieved source chunk card with dense/BM25/RRF scores."""
    score = source.get("score", 0.0)
    source_file = source.get("source_file", "Unknown")
    page = source.get("page_number")
    text = source.get("text", "")[:400]
    page_str = f" (Page {page})" if page else ""

    with st.expander(f"📄 Source {index}: {source_file}{page_str} — Score: {score:.4f}"):
        col1, col2 = st.columns([2, 1])
        with col1:
            st.markdown(f"**File:** `{source_file}`")
        with col2:
            if source.get("rrf_score") is not None:
                st.markdown(f"**RRF:** `{source['rrf_score']:.4f}`")

        st.markdown("---")
        st.markdown(f"*{text}*")

        if source.get("dense_score") is not None or source.get("sparse_score") is not None:
            st.markdown("**Score Breakdown:**")
            cols = st.columns(2)
            if source.get("dense_score") is not None:
                cols[0].metric("Dense (Semantic)", f"{source['dense_score']:.3f}")
            if source.get("sparse_score") is not None:
                cols[1].metric("BM25 (Keyword)", f"{source['sparse_score']:.3f}")


def render_chat_message(role: str, content: str, metadata: dict | None = None):
    """Render a chat message with verification and latency metadata."""
    if role == "user":
        st.markdown(
            f'<div class="user-message">🧑 <b>You:</b> {content}</div>',
            unsafe_allow_html=True,
        )
        return

    st.markdown(
        f'<div class="assistant-message">🤖 <b>Assistant:</b> {content}</div>',
        unsafe_allow_html=True,
    )

    if metadata:
        if metadata.get("abstained"):
            st.warning("Abstained: answer faithfulness fell below the configured threshold.")

        cols = st.columns(4)
        verified = metadata.get("verified", False)
        faithfulness = metadata.get("faithfulness_score")
        if verified and faithfulness is not None:
            cols[0].metric("Faithfulness (Verified)", f"{faithfulness:.2f}")
        else:
            cols[0].metric("Faithfulness", "Not verified")

        if metadata.get("search_time_ms") is not None:
            cols[1].metric("Search", f"{metadata['search_time_ms']:.0f}ms")
        if metadata.get("generation_time_ms") is not None:
            cols[2].metric("Generation", f"{metadata['generation_time_ms']:.0f}ms")
        if metadata.get("total_time_ms") is not None:
            cols[3].metric("Total", f"{metadata['total_time_ms']:.0f}ms")


# ============================================
# Main Application
# ============================================

def main():
    st.title("🔍 Enterprise RAG Pipeline")
    st.markdown("*Hybrid document retrieval (BGE-small + BM25 RRF) and grounded question answering*")

    # Sidebar
    with st.sidebar:
        st.header("⚙️ Configuration")

        collections = get_collections()
        collection = st.selectbox("Vector Collection", collections, index=0)

        st.divider()

        st.subheader("🔎 Search Settings")
        top_k = st.slider("Number of sources", 1, 20, 5)
        search_mode = st.selectbox(
            "Search Mode",
            ["hybrid", "dense", "sparse"],
            index=0,
            format_func=lambda x: {
                "hybrid": "Hybrid (Dense + BM25 RRF)",
                "dense": "Semantic Only (Dense)",
                "sparse": "Keyword Only (BM25)",
            }[x],
        )

        st.divider()

        st.subheader("🤖 Generation Settings")
        temperature = st.slider("Temperature", 0.0, 1.0, 0.1, 0.05)
        verify_answer = st.checkbox("Verify answer faithfulness", value=True)
        min_faithfulness = st.slider(
            "Abstain below faithfulness (0 = off)",
            0.0, 1.0, 0.0, 0.05,
        )
        use_reranking = st.checkbox("Enable cross-encoder reranking", value=False)

        st.divider()

        st.subheader("🔐 Access Scope (Optional ACL)")
        query_tenant = st.text_input("Tenant ID", value="", key="query_tenant")
        query_roles_raw = st.text_input("Roles (comma-separated)", value="", key="query_roles")

        st.divider()

        st.subheader("📊 System Status")
        health = check_api_health()
        if health.get("status") == "healthy":
            st.success("✅ All Systems Operational")
        elif health.get("status") == "degraded":
            st.warning("⚠️ System Degraded")
        else:
            st.error("❌ API Offline")

        for service, status in health.get("services", {}).items():
            icon = "✅" if status == "healthy" else "❌"
            st.text(f"{icon} {service.capitalize()}")

        st.divider()

        if st.button("🗑️ Clear Chat History"):
            st.session_state.messages = []
            st.rerun()

    # Main Tabs
    tab1, tab2, tab3 = st.tabs(["💬 Chat", "📄 Documents", "📈 Analytics"])

    # Chat Tab
    with tab1:
        for message in st.session_state.messages:
            render_chat_message(
                message["role"],
                message["content"],
                message.get("metadata"),
            )

            if message["role"] == "assistant" and message.get("sources"):
                with st.expander("📚 View Sources", expanded=False):
                    for i, source in enumerate(message["sources"], 1):
                        render_source_card(source, i)

                if message.get("query_id"):
                    col1, col2, _ = st.columns([1, 1, 4])
                    with col1:
                        if st.button("👍", key=f"pos_{message['query_id']}"):
                            submit_feedback(message["query_id"], helpful=True)
                            st.success("Thanks for your feedback!")
                    with col2:
                        if st.button("👎", key=f"neg_{message['query_id']}"):
                            submit_feedback(message["query_id"], helpful=False)
                            st.info("Feedback recorded.")

        query = st.chat_input("Ask a question about your documents...")
        if query:
            st.session_state.messages.append({"role": "user", "content": query})

            with st.spinner("🔍 Retrieving passages and generating answer..."):
                query_id = str(uuid.uuid4())
                response = rag_query(
                    query=query,
                    top_k=top_k,
                    temperature=temperature,
                    collection=collection,
                    mode=search_mode,
                    verify=verify_answer,
                    min_faithfulness=min_faithfulness if min_faithfulness > 0 else None,
                    use_reranking=use_reranking,
                    tenant_id=query_tenant.strip() or None,
                    roles=_parse_roles(query_roles_raw),
                )

                if "error" in response:
                    st.error(f"Error: {response['error']}")
                else:
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": response.get("answer", "No answer generated."),
                        "query_id": query_id,
                        "sources": response.get("sources", []),
                        "citations": response.get("citations", []),
                        "metadata": {
                            "faithfulness_score": response.get("faithfulness_score"),
                            "verified": response.get("verified", False),
                            "abstained": response.get("abstained", False),
                            "search_time_ms": response.get("search_time_ms"),
                            "generation_time_ms": response.get("generation_time_ms"),
                            "total_time_ms": response.get("total_time_ms"),
                            "model": response.get("model"),
                        },
                    })

            st.rerun()

    # Documents Tab
    with tab2:
        st.subheader("📄 Document Management")
        col1, col2 = st.columns([1, 1])

        with col1:
            st.markdown("### Upload New Documents")
            upload_tenant = st.text_input("Document Tenant ID (optional)", value="", key="upload_tenant")
            upload_roles = st.text_input("Allowed Roles (comma-separated, optional)", value="", key="upload_roles")
            uploaded_files = st.file_uploader(
                "Drop files here or click to browse",
                type=["pdf", "docx", "txt", "md"],
                accept_multiple_files=True,
                help="Supported formats: PDF, DOCX, TXT, MD",
            )

            if uploaded_files:
                st.markdown("**Selected files:**")
                for file in uploaded_files:
                    st.text(f"📎 {file.name} ({file.size / 1024:.1f} KB)")

                if st.button("📤 Upload & Process", type="primary"):
                    progress = st.progress(0)
                    total_steps = len(uploaded_files) * 2
                    step = 0

                    for file in uploaded_files:
                        with st.spinner(f"Uploading {file.name}..."):
                            result = upload_document(file, upload_tenant, upload_roles)
                        step += 1
                        progress.progress(step / total_steps)

                        if "error" in result:
                            st.error(f"Failed to upload {file.name}: {result['error']}")
                            continue

                        file_id = result.get("file_id")
                        if file_id:
                            with st.spinner(f"Processing {file.name}..."):
                                process_result = process_document(file_id)

                            if "error" in process_result:
                                st.warning(f"⚠️ {file.name}: {process_result['error']}")
                            else:
                                chunks = process_result.get("chunks_created", 0)
                                st.session_state.uploaded_docs.append({
                                    "file_id": file_id,
                                    "filename": file.name,
                                    "chunks": chunks,
                                })
                                st.success(f"✅ {file.name} processed: {chunks} chunks indexed!")

                        step += 1
                        progress.progress(step / total_steps)

            if st.session_state.uploaded_docs:
                st.markdown("### Indexed This Session")
                for doc in list(st.session_state.uploaded_docs):
                    d_col1, d_col2 = st.columns([3, 1])
                    d_col1.text(f"{doc['filename']} ({doc['chunks']} chunks)")
                    if d_col2.button("Delete", key=f"del_{doc['file_id']}"):
                        del_res = delete_document_api(doc["file_id"])
                        if "error" in del_res:
                            st.error(del_res["error"])
                        else:
                            st.session_state.uploaded_docs = [
                                d for d in st.session_state.uploaded_docs if d["file_id"] != doc["file_id"]
                            ]
                            st.success(f"Deleted {doc['filename']}.")
                            st.rerun()

        with col2:
            st.markdown("### Collection Info")
            try:
                response = httpx.get(f"{RAG_API_URL}/collections/{collection}", timeout=5)
                if response.status_code == 200:
                    info = response.json()
                    st.metric("Total Vectors", f"{info.get('vectors_count', 0):,}")
                    st.metric("Total Points", f"{info.get('points_count', 0):,}")
                    st.metric("Status", info.get("status", "Unknown"))
                else:
                    st.info("Collection not created yet (upload a document to initialize).")
            except Exception:
                st.info("Could not fetch collection info")

    # Analytics Tab
    with tab3:
        st.subheader("📈 Pipeline Analytics")
        metrics = get_metrics()

        if metrics:
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Collections", len(metrics.get("collections", [])))
            col2.metric("Total Chunks", f"{metrics.get('total_chunks', 0):,}")
            col3.metric("Queries Served", metrics.get("queries_total", 0))
            avg_time = metrics.get("avg_response_time_ms", 0)
            col4.metric("Avg Response Time", f"{avg_time:.0f}ms" if avg_time else "N/A")

            st.divider()

            col1, col2 = st.columns(2)
            with col1:
                st.markdown("### System Configuration")
                avg_faith = metrics.get("avg_faithfulness_score")
                st.json({
                    "LLM Provider": metrics.get("llm_provider", "Unknown"),
                    "LLM Model": metrics.get("llm_model", "Unknown"),
                    "Embedding Model": metrics.get("embedding_model", "Unknown"),
                    "Reranker Ready": metrics.get("reranker_available", False),
                    "Abstained Queries": metrics.get("abstained_total", 0),
                    "Documents Ingested": metrics.get("ingestions_total", 0),
                    "Avg Faithfulness": f"{avg_faith:.2f}" if avg_faith is not None else "N/A",
                })

            with col2:
                st.markdown("### Collections")
                collections_data = metrics.get("collections", [])
                if collections_data:
                    for coll in collections_data:
                        st.markdown(
                            f"**{coll['name']}**\n"
                            f"- Vectors: {coll.get('vectors_count', 0):,}\n"
                            f"- Points: {coll.get('points_count', 0):,}\n"
                            f"- Status: {coll.get('status', 'Unknown')}"
                        )
                else:
                    st.info("No collections indexed yet.")
        else:
            st.warning("Could not fetch metrics from API.")


if __name__ == "__main__":
    main()
