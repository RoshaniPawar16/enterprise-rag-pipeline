#!/usr/bin/env python3
"""
Qdrant Collection Initialization Script

Sets up Qdrant vector collections matching the default embedding model:
- Dense vectors: BAAI/bge-small-en-v1.5 (384-dim, cosine similarity)
- Payload indexes on source_file, page_number, semantic_type, importance_score

Note: Sparse keyword search is handled by rank-bm25 (BM25Okapi) in HybridRetriever
using the chunk text stored in each point's payload.
"""

import os
import sys
from typing import Any

import structlog
from qdrant_client import QdrantClient, models
from qdrant_client.http.exceptions import UnexpectedResponse

logger = structlog.get_logger(__name__)

QDRANT_HOST = os.getenv("QDRANT_HOST", "localhost")
QDRANT_PORT = int(os.getenv("QDRANT_PORT", 6333))
DEFAULT_DENSE_DIM = 384  # BAAI/bge-small-en-v1.5

COLLECTIONS = {
    "enterprise_docs": {
        "description": "Main document collection for hybrid RAG (BGE-small dense + BM25 sparse)",
        "dense_dim": DEFAULT_DENSE_DIM,
    },
}


def create_collection(
    client: QdrantClient,
    collection_name: str,
    config: dict[str, Any],
    recreate: bool = False,
) -> bool:
    """Create a Qdrant collection for dense vector search and payload filtering."""
    logger.info("Creating collection", name=collection_name, config=config)

    try:
        existing = client.get_collection(collection_name)
        if existing and not recreate:
            logger.info("Collection already exists", name=collection_name)
            return True
        if existing and recreate:
            logger.warning("Deleting existing collection", name=collection_name)
            client.delete_collection(collection_name)
    except UnexpectedResponse:
        pass

    vectors_config = {
        "dense": models.VectorParams(
            size=config["dense_dim"],
            distance=models.Distance.COSINE,
        ),
    }
    sparse_vectors_config = {
        "sparse": models.SparseVectorParams(),
    }

    try:
        client.create_collection(
            collection_name=collection_name,
            vectors_config=vectors_config,
            sparse_vectors_config=sparse_vectors_config,
        )
        _create_payload_indexes(client, collection_name)
        logger.info("Collection created successfully", name=collection_name)
        return True
    except Exception as exc:
        logger.error("Failed to create collection", name=collection_name, error=str(exc))
        return False


def _create_payload_indexes(client: QdrantClient, collection_name: str) -> None:
    """Create payload indexes for frequently filtered metadata and ACL fields."""
    index_fields = [
        ("source_file", models.PayloadSchemaType.KEYWORD),
        ("file_id", models.PayloadSchemaType.KEYWORD),
        ("tenant_id", models.PayloadSchemaType.KEYWORD),
        ("allowed_roles", models.PayloadSchemaType.KEYWORD),
        ("page_number", models.PayloadSchemaType.INTEGER),
        ("semantic_type", models.PayloadSchemaType.KEYWORD),
        ("importance_score", models.PayloadSchemaType.FLOAT),
    ]

    for field_name, field_type in index_fields:
        try:
            client.create_payload_index(
                collection_name=collection_name,
                field_name=field_name,
                field_schema=field_type,
            )
        except Exception as exc:
            logger.debug("Index creation skipped", field=field_name, error=str(exc))


def verify_collection(
    client: QdrantClient,
    collection_name: str = "enterprise_docs",
    dense_dim: int = DEFAULT_DENSE_DIM,
) -> bool:
    """Insert a temporary point, verify dense query_points retrieval, and delete it."""
    import uuid
    import numpy as np

    test_dense = np.random.rand(dense_dim).astype(np.float32).tolist()
    test_point_id = str(uuid.uuid4())

    try:
        client.upsert(
            collection_name=collection_name,
            points=[
                models.PointStruct(
                    id=test_point_id,
                    vector={
                        "dense": test_dense,
                        "sparse": models.SparseVector(indices=[1, 42], values=[1.0, 0.5]),
                    },
                    payload={
                        "text": "Verification test chunk",
                        "source_file": "verify.txt",
                    },
                )
            ],
        )
        response = client.query_points(
            collection_name=collection_name,
            query=test_dense,
            using="dense",
            limit=1,
            with_payload=True,
        )
        client.delete(
            collection_name=collection_name,
            points_selector=models.PointIdsList(points=[test_point_id]),
        )
        return len(response.points) > 0
    except Exception as exc:
        logger.error("Collection verification error", error=str(exc))
        return False


def initialize_all_collections(
    host: str = QDRANT_HOST,
    port: int = QDRANT_PORT,
    recreate: bool = False,
) -> dict[str, bool]:
    """Initialize all configured collections."""
    client = QdrantClient(host=host, port=port, check_compatibility=False)
    try:
        client.get_collections()
    except Exception as exc:
        logger.error("Failed to connect to Qdrant", error=str(exc))
        return {}

    return {
        name: create_collection(client, name, config, recreate=recreate)
        for name, config in COLLECTIONS.items()
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Initialize Qdrant collections")
    parser.add_argument("--host", default=QDRANT_HOST)
    parser.add_argument("--port", type=int, default=QDRANT_PORT)
    parser.add_argument("--recreate", action="store_true")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()

    results = initialize_all_collections(args.host, args.port, recreate=args.recreate)
    if args.verify and results.get("enterprise_docs", False):
        client = QdrantClient(host=args.host, port=args.port, check_compatibility=False)
        ok = verify_collection(client, "enterprise_docs")
        print(f"Verification: {'PASSED' if ok else 'FAILED'}")
        if not ok:
            sys.exit(1)

    if not results or not all(results.values()):
        sys.exit(1)
