"""Load chunk embeddings into Qdrant.

Run with `python -m index_qdrant`. It drops and recreates the collection, so the
work lives in main() rather than at import time: importing this module (e.g. from
a test) must never delete the index.
"""

import json
import os
import uuid
from pathlib import Path

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

COLLECTION_NAME = "finance_chunks"
ROOT = Path(__file__).resolve().parent.parent  # project root
EMBEDDINGS_PATH = ROOT / "data" / "embeddings" / "chunks_with_embeddings.jsonl"
BATCH_SIZE = 256


def point_id(chunk_id: str) -> str:
    """Deterministic point ID, so re-indexing the same chunk overwrites it."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))


def to_point(chunk: dict) -> PointStruct:
    return PointStruct(
        id=point_id(chunk["chunk_id"]),
        vector=chunk["vector_embedding"],
        payload={
            "chunk_id": chunk["chunk_id"],
            "document_id": chunk["document_id"],
            "text": chunk["text"],
            "ticker": chunk.get("ticker"),
            "company": chunk.get("company"),
            "document_type": chunk.get("document_type"),
            "fiscal_period": chunk.get("fiscal_period"),
            "source_uri": chunk.get("source_uri"),
        },
    )


def main() -> None:
    client = QdrantClient(host=os.getenv("QDRANT_HOST", "localhost"),
                          port=int(os.getenv("QDRANT_PORT", "6333")))

    with EMBEDDINGS_PATH.open("r", encoding="utf-8") as f:
        chunks = [json.loads(line) for line in f]
    if not chunks:
        raise RuntimeError(f"No chunks found in {EMBEDDINGS_PATH}")

    if client.collection_exists(COLLECTION_NAME):
        client.delete_collection(COLLECTION_NAME)
    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=len(chunks[0]["vector_embedding"]),
                                    distance=Distance.COSINE),
    )

    # Upload in batches: one huge request can exceed Qdrant's payload limit.
    for start in range(0, len(chunks), BATCH_SIZE):
        batch = [to_point(c) for c in chunks[start:start + BATCH_SIZE]]
        client.upsert(collection_name=COLLECTION_NAME, points=batch)
    print(f"Indexed {len(chunks)} chunks into '{COLLECTION_NAME}'")


if __name__ == "__main__":
    main()
