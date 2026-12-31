"""
Deterministic Information Retrieval (IR) Evaluation Harness.

Evaluates retrieval quality directly against ground-truth required sections in
``tests/evaluation/test_cases.json`` with zero LLM-judge noise and no API keys:
- Recall@1, Recall@3, Recall@5 (fraction of required sections retrieved in top-k)
- MRR@5 (mean reciprocal rank of the first relevant chunk)
- nDCG@5 (normalized discounted cumulative gain over required sections)
- p50 / p95 search latency (ms)

Compares:
- Sparse BM25 on raw chunks vs. contextual header-prepended chunks
- Chunk size ablation (120 vs. 250 words)
- Optionally dense & hybrid RRF when sentence-transformers is installed

Usage:
    python -m src.evaluation.ir_eval --output tests/evaluation/ir_results.json
"""

import argparse
import json
import math
import os
import re
import statistics
import sys
import time
import zlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from chunker import ChunkingStrategy, SemanticChunker
from embedding_engine import HybridEmbedder, tokenize_text
from retriever import HybridRetriever, SearchMode


# Deterministic section header mapping matching tests/evaluation/test_cases.json
SECTION_SPECS: list[tuple[str, str, str]] = [
    ("chapter_1_company_overview", "CHAPTER 1: COMPANY OVERVIEW", "Company Overview"),
    ("chapter_2_working_hours", "Working Hours", "Working Hours"),
    ("chapter_2_remote_work", "Remote Work Policy", "Remote Work Policy"),
    ("chapter_2_annual_leave", "Annual Leave", "Annual Leave"),
    ("chapter_2_sick_leave", "Sick Leave", "Sick Leave"),
    ("chapter_3_salary_reviews", "Salary Reviews", "Salary Reviews"),
    ("chapter_3_pension", "Pension Scheme", "Pension Scheme"),
    ("chapter_3_health_insurance", "Health Insurance", "Health Insurance"),
    ("chapter_4_training_budget", "Training Budget", "Training Budget"),
    ("chapter_4_mentorship", "Mentorship Programme", "Mentorship Programme"),
    ("chapter_4_career_progression", "Career Progression", "Career Progression"),
    ("chapter_5_password", "Password Requirements", "Password Requirements"),
    ("chapter_5_data_classification", "Data Classification", "Data Classification"),
    ("chapter_5_gdpr", "GDPR Compliance", "GDPR Compliance"),
    ("chapter_6_contact", "CHAPTER 6: CONTACT INFORMATION", "Contact Information"),
]


class _TransformersBGEEncoder:
    """Direct transformers loader for BAAI/bge-small-en-v1.5 (CLS pooling + L2 norm) when sentence-transformers is absent."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5"):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        self.device = (
            "mps" if torch.backends.mps.is_available()
            else "cuda" if torch.cuda.is_available()
            else "cpu"
        )
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device).eval()
        self._dim = int(self.model.config.hidden_size)

    def get_sentence_embedding_dimension(self) -> int:
        return self._dim

    def encode(self, texts, batch_size=32, show_progress_bar=False, convert_to_numpy=True):
        all_vecs = []
        with self.torch.inference_mode():
            for i in range(0, len(texts), batch_size):
                batch = list(texts[i : i + batch_size])
                encoded = self.tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=512,
                    return_tensors="pt",
                ).to(self.device)
                out = self.model(**encoded)
                # BGE v1.5 uses CLS token pooling followed by L2 normalization
                cls = out.last_hidden_state[:, 0]
                cls = self.torch.nn.functional.normalize(cls, p=2, dim=-1)
                all_vecs.append(cls.cpu().numpy().astype(np.float32))
        return np.vstack(all_vecs) if all_vecs else np.empty((0, self._dim), dtype=np.float32)


def _load_bge_encoder(model_name: str = "BAAI/bge-small-en-v1.5"):
    try:
        from sentence_transformers import SentenceTransformer
        return SentenceTransformer(model_name)
    except ImportError:
        return _TransformersBGEEncoder(model_name)


class _OfflineTFEmbedder:
    """Fast local dense vector encoder (hashed bag-of-words cosine) when torch is absent."""

    def __init__(self, dim: int = 384):
        self._dim = dim

    def get_sentence_embedding_dimension(self) -> int:
        return self._dim

    def encode(self, texts, batch_size=32, show_progress_bar=False, convert_to_numpy=True):
        out = np.zeros((len(texts), self._dim), dtype=np.float32)
        for i, text in enumerate(texts):
            for tok in tokenize_text(text):
                h = zlib.crc32(tok.encode("utf-8")) % self._dim
                out[i, h] += 1.0
            norm = np.linalg.norm(out[i])
            if norm > 0:
                out[i] /= norm
        return out


class _LocalQdrant:
    """Minimal in-memory Qdrant store for reproducible offline IR evaluation."""

    def __init__(self):
        self.store: dict[str, dict] = {}

    def get_collection(self, collection_name: str):
        if collection_name not in self.store:
            raise ValueError("missing")
        return SimpleNamespace(points_count=len(self.store[collection_name]), status="green")

    def create_collection(self, collection_name: str, vectors_config=None, sparse_vectors_config=None):
        self.store.setdefault(collection_name, {})

    def upsert(self, collection_name: str, points: list):
        col = self.store.setdefault(collection_name, {})
        for p in points:
            vec = p.vector["dense"] if isinstance(p.vector, dict) else p.vector
            col[str(p.id)] = {
                "id": str(p.id),
                "vector": np.asarray(vec, dtype=np.float32),
                "payload": dict(p.payload or {}),
            }

    def query_points(self, collection_name: str, query: list[float], using="dense", query_filter=None, limit=10, with_payload=True):
        col = self.store.get(collection_name, {})
        q = np.asarray(query, dtype=np.float32)
        qn = np.linalg.norm(q) or 1.0
        scored = []
        for entry in col.values():
            v = entry["vector"]
            vn = np.linalg.norm(v) or 1.0
            score = float(np.dot(q, v) / (qn * vn))
            scored.append(SimpleNamespace(id=entry["id"], score=score, payload=dict(entry["payload"])))
        scored.sort(key=lambda x: x.score, reverse=True)
        return SimpleNamespace(points=scored[:limit])

    def scroll(self, collection_name: str, limit=256, offset=None, with_payload=True, with_vectors=False):
        col = self.store.get(collection_name, {})
        return [SimpleNamespace(id=e["id"], payload=dict(e["payload"])) for e in col.values()], None


def parse_handbook_sections(text: str) -> list[dict]:
    """Slice handbook text into labeled section blocks matching test_cases.json tags."""
    positions: list[tuple[int, str, str]] = []
    for sec_id, marker, title in SECTION_SPECS:
        match = re.search(re.escape(marker), text)
        if match:
            positions.append((match.start(), sec_id, title))
    positions.sort(key=lambda item: item[0])

    sections = []
    for i, (start, sec_id, title) in enumerate(positions):
        end = positions[i + 1][0] if i + 1 < len(positions) else len(text)
        body = text[start:end].strip()
        sections.append({"section_id": sec_id, "title": title, "text": body})
    return sections


def build_chunks(
    handbook_text: str,
    chunk_size: int,
    chunk_overlap: int,
    prepend_context_header: bool,
) -> list[dict]:
    chunker = SemanticChunker(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        strategy=ChunkingStrategy.SEMANTIC,
    )
    sections = parse_handbook_sections(handbook_text)

    if prepend_context_header:
        # Section-aware contextual chunking: keep section boundaries and prepend
        # document + section context to each chunk before indexing.
        docs = []
        idx = 0
        for sec in sections:
            sec_chunks = chunker.chunk(sec["text"], source_file="company_handbook.txt", page_number=1)
            for c in sec_chunks:
                contextual_text = (
                    f"Document: ACME Corporation Employee Handbook | Section: {sec['title']}\n"
                    f"{c.text}"
                )
                docs.append({
                    "id": f"ctx_{idx}",
                    "text": contextual_text,
                    "metadata": {
                        "source_file": "company_handbook.txt",
                        "section_ids": [sec["section_id"]],
                    },
                })
                idx += 1
        return docs

    # Raw flat chunking (current default): chunk the whole file without section headers
    raw_chunks = chunker.chunk(handbook_text, source_file="company_handbook.txt", page_number=1)
    # Tag each raw chunk with every section whose body overlaps it
    sec_spans = []
    cursor = 0
    for sec in sections:
        pos = handbook_text.find(sec["text"], cursor)
        if pos != -1:
            sec_spans.append((pos, pos + len(sec["text"]), sec["section_id"]))
            cursor = pos

    docs = []
    for idx, c in enumerate(raw_chunks):
        start = handbook_text.find(c.text[:80])
        if start == -1:
            matched_sections = []
        else:
            end = start + len(c.text)
            matched_sections = [
                sid for s_start, s_end, sid in sec_spans if not (end <= s_start or start >= s_end)
            ]
        docs.append({
            "id": f"raw_{idx}",
            "text": c.text,
            "metadata": {
                "source_file": "company_handbook.txt",
                "section_ids": matched_sections,
            },
        })
    return docs


def compute_ndcg(retrieved_section_lists: list[list[str]], required: set[str], k: int) -> float:
    if not required:
        return 1.0
    seen: set[str] = set()
    dcg = 0.0
    for rank, sec_ids in enumerate(retrieved_section_lists[:k], start=1):
        new_hits = [s for s in sec_ids if s in required and s not in seen]
        if new_hits:
            seen.update(new_hits)
            dcg += 1.0 / math.log2(rank + 1)
    ideal_hits = min(len(required), k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


def evaluate_config(
    name: str,
    docs: list[dict],
    test_cases: list[dict],
    mode: SearchMode,
    dense_model,
    reranker=None,
    multi_query: bool = False,
) -> dict:
    qdrant = _LocalQdrant()
    embedder = HybridEmbedder(dense_model=dense_model, cache_embeddings=False)
    retriever = HybridRetriever(
        collection_name="eval_handbook",
        client=qdrant,
        embedder=embedder,
    )
    retriever.upsert_documents(docs, collection="eval_handbook")

    r1_list, r3_list, r5_list, mrr5_list, ndcg5_list = [], [], [], [], []
    by_type: dict[str, list[dict]] = {}
    latencies_ms: list[float] = []
    unanswerable_top_scores: list[float] = []

    for tc in test_cases:
        required = set(tc.get("contexts_required") or [])
        t0 = time.perf_counter()
        fetch_k = 12 if reranker is not None else 5
        if multi_query:
            resp = retriever.multi_query_search(query=tc["question"], top_k=fetch_k, mode=mode)
        else:
            resp = retriever.search(query=tc["question"], top_k=fetch_k, mode=mode)

        results = list(resp.results)
        if reranker is not None and results:
            reranked = reranker.rerank_with_scores(
                query=tc["question"],
                documents=[r.text for r in results],
                top_k=5,
            )
            results = [results[item.index] for item in reranked if 0 <= item.index < len(results)]
        else:
            results = results[:5]

        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        if not required:
            top_score = results[0].score if results else 0.0
            unanswerable_top_scores.append(top_score)
            continue

        retrieved_secs = [r.metadata.get("section_ids", []) for r in results]

        def recall_at(k: int) -> float:
            found = {s for sec_list in retrieved_secs[:k] for s in sec_list}
            return len(found & required) / len(required)

        rr = 0.0
        for rank, sec_list in enumerate(retrieved_secs[:5], start=1):
            if set(sec_list) & required:
                rr = 1.0 / rank
                break

        r1 = recall_at(1)
        r3 = recall_at(3)
        r5 = recall_at(5)
        ndcg5 = compute_ndcg(retrieved_secs, required, 5)

        r1_list.append(r1)
        r3_list.append(r3)
        r5_list.append(r5)
        mrr5_list.append(rr)
        ndcg5_list.append(ndcg5)

        rtype = tc["reasoning_type"]
        by_type.setdefault(rtype, []).append({
            "r1": r1, "r3": r3, "r5": r5, "mrr5": rr, "ndcg5": ndcg5,
        })

    lat_sorted = sorted(latencies_ms)
    p50 = statistics.median(lat_sorted)
    p95 = lat_sorted[min(len(lat_sorted) - 1, int(0.95 * len(lat_sorted)))]

    type_summary = {}
    for rtype, items in sorted(by_type.items()):
        type_summary[rtype] = {
            "count": len(items),
            "recall_at_1": round(sum(x["r1"] for x in items) / len(items), 4),
            "recall_at_3": round(sum(x["r3"] for x in items) / len(items), 4),
            "recall_at_5": round(sum(x["r5"] for x in items) / len(items), 4),
            "mrr_at_5": round(sum(x["mrr5"] for x in items) / len(items), 4),
            "ndcg_at_5": round(sum(x["ndcg5"] for x in items) / len(items), 4),
        }

    return {
        "config": name,
        "mode": mode.value,
        "num_chunks": len(docs),
        "cases_evaluated": len(r5_list),
        "unanswerable_cases": len(unanswerable_top_scores),
        "recall_at_1": round(sum(r1_list) / len(r1_list), 4),
        "recall_at_3": round(sum(r3_list) / len(r3_list), 4),
        "recall_at_5": round(sum(r5_list) / len(r5_list), 4),
        "mrr_at_5": round(sum(mrr5_list) / len(mrr5_list), 4),
        "ndcg_at_5": round(sum(ndcg5_list) / len(ndcg5_list), 4),
        "p50_ms": round(p50, 3),
        "p95_ms": round(p95, 3),
        "by_type": type_summary,
    }


def evaluate_ops_corpus(
    corpus_dir: Path,
    ops_cases_path: Path,
    dense_model,
    reranker=None,
) -> list[dict]:
    """Evaluate BM25, BGE dense, Hybrid RRF, Multi-Query, and Reranker on multi-doc ops files (PDF + MD)."""
    from document_processor import process_document

    chunker = SemanticChunker(chunk_size=120, chunk_overlap=20, strategy=ChunkingStrategy.SEMANTIC)
    docs = []
    idx = 0
    for path in sorted(corpus_dir.iterdir()):
        if path.suffix.lower() not in {".pdf", ".md", ".txt", ".docx"}:
            continue
        processed = process_document(str(path))
        for page in processed.pages:
            for chunk in chunker.chunk(page.text, source_file=path.name, page_number=page.page_number):
                docs.append({
                    "id": f"ops_{idx}",
                    "text": f"File: {path.name} (Page {page.page_number})\n{chunk.text}",
                    "metadata": {
                        "source_file": path.name,
                        "page_number": page.page_number,
                        "section_ids": [path.name],
                    },
                })
                idx += 1

    with open(ops_cases_path, encoding="utf-8") as f:
        raw_cases = json.load(f)["test_cases"]

    # Map ops cases into the same evaluator shape (required_files -> contexts_required)
    mapped_cases = [
        {
            "id": tc["id"],
            "question": tc["question"],
            "contexts_required": tc["required_files"],
            "reasoning_type": tc["reasoning_type"],
        }
        for tc in raw_cases
    ]

    configs = [
        ("ops_bm25", SearchMode.SPARSE, None, False),
        ("ops_dense", SearchMode.DENSE, None, False),
        ("ops_hybrid_rrf", SearchMode.HYBRID, None, False),
        ("ops_hybrid_multi_query", SearchMode.HYBRID, None, True),
    ]
    if reranker is not None:
        configs.append(("ops_hybrid_reranked", SearchMode.HYBRID, reranker, False))

    out = []
    for name, mode, rr, mq in configs:
        out.append(evaluate_config(name, docs, mapped_cases, mode, dense_model, reranker=rr, multi_query=mq))
    return out


def main():
    parser = argparse.ArgumentParser(description="Run deterministic IR retrieval evaluation")
    parser.add_argument("--handbook", default="sample_data/company_handbook.txt")
    parser.add_argument("--test-cases", default="tests/evaluation/test_cases.json")
    parser.add_argument("--output", default="tests/evaluation/ir_results.json")
    parser.add_argument("--use-bge", action="store_true", help="Load real BAAI/bge-small-en-v1.5 instead of offline hash-dense")
    parser.add_argument("--use-reranker", action="store_true", help="Also run local cross-encoder reranker ablation")
    parser.add_argument("--ops-corpus", default="", help="Optional multi-doc ops corpus directory (e.g. sample_data/ops_docs)")
    parser.add_argument("--ops-cases", default="tests/evaluation/ops_test_cases.json")
    args = parser.parse_args()

    handbook_text = Path(args.handbook).read_text(encoding="utf-8")
    with open(args.test_cases, encoding="utf-8") as f:
        test_cases = json.load(f)["test_cases"]

    if args.use_bge:
        dense_model = _load_bge_encoder("BAAI/bge-small-en-v1.5")
        dense_label = "BAAI/bge-small-en-v1.5"
    else:
        dense_model = _OfflineTFEmbedder(dim=384)
        dense_label = "offline-bow-cosine-384"

    reranker = None
    reranker_label = None
    if args.use_reranker:
        from reranker import LocalCrossEncoderReranker
        reranker = LocalCrossEncoderReranker()
        reranker_label = reranker.model_name

    ctx_docs = build_chunks(handbook_text, 120, 20, True)
    raw_250 = build_chunks(handbook_text, 250, 40, False)
    raw_120 = build_chunks(handbook_text, 120, 20, False)

    runs = [
        ("bm25_raw_250", raw_250, SearchMode.SPARSE, None, False),
        ("bm25_raw_120", raw_120, SearchMode.SPARSE, None, False),
        ("bm25_contextual_120", ctx_docs, SearchMode.SPARSE, None, False),
        ("dense_contextual_120", ctx_docs, SearchMode.DENSE, None, False),
        ("hybrid_rrf_raw_250", raw_250, SearchMode.HYBRID, None, False),
        ("hybrid_rrf_contextual_120", ctx_docs, SearchMode.HYBRID, None, False),
        ("hybrid_multi_query_120", ctx_docs, SearchMode.HYBRID, None, True),
    ]
    if reranker is not None:
        runs.append(("hybrid_reranked_120", ctx_docs, SearchMode.HYBRID, reranker, False))

    results = []
    for name, docs, mode, rr, mq in runs:
        res = evaluate_config(name, docs, test_cases, mode, dense_model, reranker=rr, multi_query=mq)
        results.append(res)

    ops_results = []
    if args.ops_corpus and Path(args.ops_corpus).is_dir():
        ops_results = evaluate_ops_corpus(Path(args.ops_corpus), Path(args.ops_cases), dense_model, reranker=reranker)

    payload = {
        "source_document": args.handbook,
        "test_cases": args.test_cases,
        "dense_encoder": dense_label,
        "reranker": reranker_label,
        "results": results,
        "ops_results": ops_results,
    }
    Path(args.output).write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"Dense encoder: {dense_label} | Reranker: {reranker_label or 'none'}")
    print(f"{'Config':<28} {'Chunks':>6} {'R@1':>7} {'R@3':>7} {'R@5':>7} {'MRR@5':>7} {'nDCG@5':>7} {'p50ms':>7} {'p95ms':>7}")
    print("-" * 92)
    for r in results + ops_results:
        print(
            f"{r['config']:<28} {r['num_chunks']:>6} {r['recall_at_1']:>7.3f} {r['recall_at_3']:>7.3f} "
            f"{r['recall_at_5']:>7.3f} {r['mrr_at_5']:>7.3f} {r['ndcg_at_5']:>7.3f} "
            f"{r['p50_ms']:>7.2f} {r['p95_ms']:>7.2f}"
        )


if __name__ == "__main__":
    main()
