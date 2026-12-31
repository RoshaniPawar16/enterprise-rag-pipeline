"""
Shared test fixtures and lightweight fakes for Enterprise RAG Pipeline tests.
"""

import os
import sys
from io import BytesIO
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))


class FakeDenseModel:
    """Deterministic offline dense encoder (8-dim normalized vectors) for unit tests."""

    def __init__(self, dimension: int = 8):
        self._dim = dimension
        self.last_inputs: list[str] = []

    def get_sentence_embedding_dimension(self) -> int:
        return self._dim

    def encode(self, texts, batch_size=32, show_progress_bar=False, convert_to_numpy=True):
        self.last_inputs = list(texts)
        vectors = []
        for text in texts:
            vec = np.zeros(self._dim, dtype=np.float32)
            for token in text.lower().split():
                idx = sum(ord(ch) for ch in token) % self._dim
                vec[idx] += 1.0
            norm = np.linalg.norm(vec)
            if norm > 0:
                vec = vec / norm
            vectors.append(vec)
        return np.vstack(vectors) if vectors else np.empty((0, self._dim), dtype=np.float32)


class InMemoryQdrantClient:
    """Minimal in-memory QdrantClient double supporting upsert, query_points, scroll, collections."""

    def __init__(self):
        self.collections: dict[str, dict[str, dict]] = {}

    def get_collection(self, collection_name: str):
        if collection_name not in self.collections:
            raise ValueError(f"Collection not found: {collection_name}")
        count = len(self.collections[collection_name])
        return SimpleNamespace(
            points_count=count,
            vectors_count=count,
            status="green",
        )

    def create_collection(self, collection_name: str, vectors_config=None, sparse_vectors_config=None):
        self.collections.setdefault(collection_name, {})

    def get_collections(self):
        return SimpleNamespace(
            collections=[SimpleNamespace(name=name) for name in self.collections]
        )

    def upsert(self, collection_name: str, points: list):
        store = self.collections.setdefault(collection_name, {})
        for p in points:
            if isinstance(p.vector, dict):
                vec = p.vector["dense"]
                sparse = p.vector.get("sparse")
            else:
                vec = p.vector
                sparse = None
            store[str(p.id)] = {
                "id": str(p.id),
                "vector": np.asarray(vec, dtype=np.float32),
                "sparse": sparse,
                "payload": dict(p.payload or {}),
            }

    @staticmethod
    def _matches_qdrant_filter(payload: dict, query_filter) -> bool:
        if query_filter is None or not getattr(query_filter, "must", None):
            return True
        for cond in query_filter.must:
            val = payload.get(cond.key)
            if getattr(cond, "match", None) is not None:
                m = cond.match
                if hasattr(m, "any") and m.any is not None:
                    if isinstance(val, list):
                        if not (set(val) & set(m.any)):
                            return False
                    elif val not in m.any:
                        return False
                elif hasattr(m, "value"):
                    if isinstance(val, list):
                        if m.value not in val:
                            return False
                    elif val != m.value:
                        return False
            if getattr(cond, "range", None) is not None:
                r = cond.range
                if r.gte is not None and (val is None or val < r.gte):
                    return False
                if r.lte is not None and (val is None or val > r.lte):
                    return False
        return True

    def delete(self, collection_name: str, points_selector):
        store = self.collections.get(collection_name, {})
        q_filter = getattr(points_selector, "filter", None)
        if q_filter is not None:
            to_del = [
                pid for pid, entry in store.items()
                if self._matches_qdrant_filter(entry["payload"], q_filter)
            ]
            for pid in to_del:
                del store[pid]

    def query_points(
        self,
        collection_name: str,
        query: list[float],
        using: str = "dense",
        query_filter=None,
        limit: int = 10,
        with_payload: bool = True,
    ):
        store = self.collections.get(collection_name, {})
        q_vec = np.asarray(query, dtype=np.float32)
        q_norm = np.linalg.norm(q_vec) or 1.0

        scored = []
        for entry in store.values():
            if not self._matches_qdrant_filter(entry["payload"], query_filter):
                continue
            v = entry["vector"]
            v_norm = np.linalg.norm(v) or 1.0
            score = float(np.dot(q_vec, v) / (q_norm * v_norm))
            scored.append(
                SimpleNamespace(
                    id=entry["id"],
                    score=score,
                    payload=dict(entry["payload"]) if with_payload else None,
                )
            )
        scored.sort(key=lambda item: item.score, reverse=True)
        return SimpleNamespace(points=scored[:limit])

    def scroll(
        self,
        collection_name: str,
        limit: int = 256,
        offset=None,
        with_payload: bool = True,
        with_vectors: bool = False,
    ):
        store = self.collections.get(collection_name, {})
        records = [
            SimpleNamespace(id=e["id"], payload=dict(e["payload"]))
            for e in store.values()
        ]
        return records, None


class InMemoryMinioClient:
    """Minimal in-memory MinIO client double supporting object metadata for ACL persistence."""

    def __init__(self):
        self.buckets: dict[str, dict[str, bytes]] = {"raw-documents": {}}
        self.metadata: dict[str, dict[str, dict[str, str]]] = {"raw-documents": {}}

    def bucket_exists(self, bucket_name: str) -> bool:
        return bucket_name in self.buckets

    def make_bucket(self, bucket_name: str) -> None:
        self.buckets.setdefault(bucket_name, {})
        self.metadata.setdefault(bucket_name, {})

    def put_object(
        self,
        bucket_name: str,
        object_name: str,
        data: BytesIO,
        length: int,
        metadata: dict[str, str] | None = None,
    ):
        self.buckets.setdefault(bucket_name, {})[object_name] = data.read(length)
        self.metadata.setdefault(bucket_name, {})[object_name] = dict(metadata or {})

    def stat_object(self, bucket_name: str, object_name: str):
        meta = self.metadata.get(bucket_name, {}).get(object_name, {})
        return SimpleNamespace(metadata=dict(meta))

    def list_objects(self, bucket_name: str, prefix: str = ""):
        bucket = self.buckets.get(bucket_name, {})
        return [
            SimpleNamespace(object_name=name)
            for name in bucket
            if name.startswith(prefix)
        ]

    def get_object(self, bucket_name: str, object_name: str):
        raw = self.buckets[bucket_name][object_name]

        class _Obj:
            def read(self):
                return raw

            def close(self):
                pass

            def release_conn(self):
                pass

        return _Obj()

    def remove_object(self, bucket_name: str, object_name: str):
        self.buckets.get(bucket_name, {}).pop(object_name, None)
        self.metadata.get(bucket_name, {}).pop(object_name, None)


@pytest.fixture
def sample_texts():
    return [
        "Employees receive 25 days of paid annual leave per calendar year.",
        "The company matches employee pension contributions up to 6 percent.",
        "Passwords must be at least 14 characters long with multi-factor authentication.",
        "Offices are located in London, Edinburgh, and Aberdeen.",
    ]


@pytest.fixture
def sample_document_text():
    return (
        "# Annual Leave Policy\n\n"
        "Full-time employees receive 25 days of paid annual leave each year, "
        "plus public holidays. Unused leave up to 5 days may carry over into Q1.\n\n"
        "# Security Guidelines\n\n"
        "All staff must enable hardware-backed multi-factor authentication and rotate "
        "API keys every 90 days. Critical incidents must be reported within 1 hour.\n\n"
        "# Conclusion\n\n"
        "In summary, these policies ensure operational compliance and team wellbeing."
    )


@pytest.fixture
def fake_dense_model():
    return FakeDenseModel(dimension=8)


@pytest.fixture
def fake_qdrant():
    return InMemoryQdrantClient()


@pytest.fixture
def fake_minio():
    return InMemoryMinioClient()
