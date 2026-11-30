from sentence_transformers import SentenceTransformer
from pathlib import Path
import json

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "chunks"
OUTPUT_DIR = Path(__file__).resolve().parent.parent / "data" / "embeddings"

INPUT_PATH = DATA_DIR / "chunks.jsonl"
OUTPUT_PATH = OUTPUT_DIR / "chunks_with_embeddings.jsonl"

MODEL_NAME = "BAAI/bge-small-en-v1.5"
BATCH_SIZE = 64

DOC_TYPE_LABELS = {"10-K": "annual report (10-K)", "ETC": "earnings call transcript"}

model = SentenceTransformer(MODEL_NAME)


def context_header(chunk: dict) -> str:
    """Identify the source so similar sentences from different docs stay distinct."""
    company = chunk.get("company") or chunk.get("ticker") or "Unknown company"
    doc_type = DOC_TYPE_LABELS.get(chunk.get("document_type"), chunk.get("document_type") or "document")
    period = chunk.get("fiscal_period") or ""
    return f"{company} | {doc_type} | {period}\n".replace(" | \n", "\n")


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with INPUT_PATH.open("r", encoding="utf-8") as fin:
        chunks = [json.loads(line) for line in fin if line.strip()]

    # Embed header + text, but keep the stored "text" clean for the LLM prompt.
    texts = [context_header(c) + c.get("text", "") for c in chunks]

    embeddings = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        normalize_embeddings=True,
        show_progress_bar=True,
    )

    with OUTPUT_PATH.open("w", encoding="utf-8") as fout:
        for chunk, vector in zip(chunks, embeddings):
            chunk["vector_embedding"] = vector.tolist()
            fout.write(json.dumps(chunk, ensure_ascii=False) + "\n")

    print(f"Embedded {len(chunks)} chunks -> {OUTPUT_PATH}")


if __name__ == "__main__":
    main()