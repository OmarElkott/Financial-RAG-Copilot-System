import os, time
from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer, CrossEncoder
from langfuse import observe, get_client

# Defaults match local dev; docker-compose sets QDRANT_HOST=qdrant
client = QdrantClient(host=os.getenv("QDRANT_HOST", "localhost"),
                      port=int(os.getenv("QDRANT_PORT", "6333")))
model = SentenceTransformer("BAAI/bge-small-en-v1.5")
reranker = CrossEncoder("BAAI/bge-reranker-base", max_length=512)

COLLECTION_NAME = "finance_chunks"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
CANDIDATES = 30


@observe(name="retrieval")
def retrieve(query: str, top_k: int = 8):
    start = time.perf_counter()

    query_vector = model.encode(QUERY_PREFIX + query, normalize_embeddings=True).tolist()
    results = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        limit=max(CANDIDATES, top_k),
    )

    chunks = []
    for hit in results.points:
        chunks.append({
            "chunk_id": hit.payload["chunk_id"],
            "document_id": hit.payload["document_id"],
            "text": hit.payload["text"],
            "ticker": hit.payload.get("ticker"),
            "company": hit.payload.get("company"),
            "document_type": hit.payload.get("document_type"),
            "fiscal_period": hit.payload.get("fiscal_period"),
            "source_uri": hit.payload.get("source_uri"),
            "score": hit.score,
        })

    if chunks:
        pairs = [
            (query, f"{c['company']} {c['document_type']} {c['fiscal_period']}: {c['text']}")
            for c in chunks
        ]
        for c, s in zip(chunks, reranker.predict(pairs)):
            c["rerank_score"] = float(s)
        chunks.sort(key=lambda c: c["rerank_score"], reverse=True)

    chunks = chunks[:top_k]

    get_client().update_current_span(metadata={
        "top_k": top_k,
        "candidates": CANDIDATES,
        "n_results": len(chunks),
        "top_vector_score": chunks[0]["score"] if chunks else None,
        "top_rerank_score": chunks[0]["rerank_score"] if chunks else None,
        "reranked": True,
        "latency_ms": round((time.perf_counter() - start) * 1000, 1),
        "chunk_ids": [c["chunk_id"] for c in chunks],
        "rerank_scores": [round(c["rerank_score"], 3) for c in chunks],
    })
    return chunks