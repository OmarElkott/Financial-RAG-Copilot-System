"""Retrieval-only evaluation: hit@k, recall@k and MRR, with no LLM calls.

run_eval.py measures the whole system but costs ~160k Groq tokens (the free tier
allows 200k/day). Retrieval is local (Qdrant + embedding model + reranker), so this
script is free and takes seconds: use it to iterate on ingestion, chunking and
retrieval, then confirm with one full run_eval.py.

Usage (Qdrant must be running):
    .venv/bin/python eval/retrieval_eval.py
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "eval"))

from score import CHUNKS_PATH, K_VALUES, QUESTIONS_PATH, norm_quote, quote_in_chunk  # noqa: E402
from retrieval import CANDIDATES, retrieve  # noqa: E402  (slow: loads models)


MRR_K = 10  # same cut-off as score.py (top_k=10), so the numbers are comparable


def main() -> None:
    questions = [json.loads(line) for line in QUESTIONS_PATH.open(encoding="utf-8")]
    chunks = {c["chunk_id"]: (norm_quote(c["text"]), c["text"])
              for c in map(json.loads, CHUNKS_PATH.open(encoding="utf-8"))}

    rows = []
    for q in questions:
        groups = q["evidence_quotes"]
        if not groups:
            continue  # unanswerable: nothing to retrieve

        def found(chunk_ids):
            return [any(quote_in_chunk(quote, chunks[cid]) for cid in chunk_ids for quote in g)
                    for g in groups]

        ids = [c["chunk_id"] for c in retrieve(q["question"], top_k=CANDIDATES)]
        first = next((i for i, cid in enumerate(ids, start=1) if any(found([cid]))), None)
        rows.append({
            "id": q["id"],
            "in_index": all(found(list(chunks))),
            "hit": {k: any(found(ids[:k])) for k in K_VALUES},
            "recall": {k: sum(found(ids[:k])) / len(groups) for k in K_VALUES},
            "rr": 1 / first if first and first <= MRR_K else 0.0,
            "first_rank": first,
        })

    n = len(rows)
    print(f"Questions with evidence: {n}   chunks in index: {len(chunks)}")
    print("hit@k    " + "  ".join(f"@{k}: {sum(r['hit'][k] for r in rows) / n:6.1%}" for k in K_VALUES))
    print("recall@k " + "  ".join(f"@{k}: {sum(r['recall'][k] for r in rows) / n:6.1%}" for k in K_VALUES))
    print(f"MRR@{MRR_K}: {sum(r['rr'] for r in rows) / n:.3f}")
    gap = [r["id"] for r in rows if not r["in_index"]]
    print(f"Ingestion gap (evidence not in any chunk): {', '.join(gap) or 'none'}")
    misses = [f"{r['id']}(rank {r['first_rank'] or '>30'})" for r in rows if not r["hit"][10]]
    print(f"Not in top 10: {', '.join(misses) or 'none'}")


if __name__ == "__main__":
    main()
