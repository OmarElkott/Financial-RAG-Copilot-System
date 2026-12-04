"""Run the labeled question set through the RAG system and save the raw results.

This script only *collects* outputs. Scoring lives in score.py, so you can change
metrics and re-score without paying for the LLM calls again.

For each question it records:
  - all reranked retrieval candidates (for hit@k / recall@k / MRR)
  - the final answer, citations, abstention flag and reason (from answer_with_citations)
  - per-stage timings

Usage (Qdrant must be running and .env must define GROQ_API_KEY):
    .venv/bin/python eval/run_eval.py --name baseline
    .venv/bin/python eval/run_eval.py --name my_change --top-k 10
"""

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import generation  # noqa: E402  (slow: loads models and connects to Qdrant)
from retrieval import CANDIDATES, retrieve  # noqa: E402
from langfuse import get_client  # noqa: E402

QUESTIONS_PATH = ROOT / "eval" / "questions.jsonl"
CHUNKS_PATH = ROOT / "data" / "chunks" / "chunks.jsonl"
RESULTS_DIR = ROOT / "eval" / "results"


def git_commit() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                              capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return None


def run_question(q: dict, top_k: int) -> dict:
    # 1) Retrieval candidates. retrieve() always fetches CANDIDATES (30) points and
    #    reranks all of them before slicing, so retrieve(q, 30)[:top_k] is exactly the
    #    list that answer_with_citations sees. Keeping all 30 also tells us whether a
    #    miss came from vector search (not in the 30) or from the reranker (ranked low).
    candidates = retrieve(q["question"], top_k=CANDIDATES)

    # 2) The full system, exactly as the API calls it.
    result = generation.answer_with_citations(
        question=q["question"], top_k=top_k, request_id=f"eval-{q['id']}"
    )

    return {
        "id": q["id"],
        "question": q["question"],
        "category": q["category"],
        "top_k": top_k,
        "answer": result["answer"],
        "abstained": result["abstained"],
        "abstain_reason": result.get("abstain_reason"),
        "citations": [c["chunk_id"] for c in result["citations"]],
        "gate_score": result.get("top_score"),
        "timings": result.get("timings", {}),
        "trace_id": result.get("trace_id"),
        "candidates": [
            {"chunk_id": c["chunk_id"], "score": c["score"], "rerank_score": c["rerank_score"]}
            for c in candidates
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the evaluation question set.")
    parser.add_argument("--name", default=datetime.now().strftime("run_%Y%m%d_%H%M"),
                        help="Results are saved to eval/results/<name>.jsonl")
    parser.add_argument("--top-k", type=int, default=10,
                        help="top_k passed to the system (API default is 10)")
    parser.add_argument("--delay", type=float, default=30,
                        help="Seconds to wait between questions. Groq's free tier allows 8,000 "
                             "tokens/minute and one question uses ~4,000, so without a pause the "
                             "client waits on 429 retries and the latency numbers become meaningless.")
    parser.add_argument("--overwrite", action="store_true",
                        help="Allow replacing an existing run with the same name.")
    args = parser.parse_args()

    questions = [json.loads(line) for line in QUESTIONS_PATH.open(encoding="utf-8")]
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / f"{args.name}.jsonl"
    if out_path.exists() and not args.overwrite:
        sys.exit(f"{out_path.relative_to(ROOT)} already exists. Pick another --name "
                 f"or pass --overwrite (runs cost ~160k Groq tokens; don't lose one by accident).")

    with out_path.open("w", encoding="utf-8") as out:
        for i, q in enumerate(questions, start=1):
            if i > 1:
                time.sleep(args.delay)
            start = time.perf_counter()
            record = None
            for attempt in (1, 2):  # retry once, after a full rate-limit window
                try:
                    record = run_question(q, args.top_k)
                    break
                except Exception as e:  # record the failure and keep going
                    record = {"id": q["id"], "question": q["question"], "category": q["category"],
                              "error": f"{type(e).__name__}: {e}"}
                    if type(e).__name__ != "RateLimitError" or attempt == 2:
                        break
                    print(f"        {q['id']} rate-limited, retrying in 60s")
                    time.sleep(60)
                    start = time.perf_counter()
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            out.flush()
            status = "ERROR" if "error" in record else (
                "abstained" if record["abstained"] else "answered")
            print(f"[{i:>2}/{len(questions)}] {q['id']} {status:<9} "
                  f"({time.perf_counter() - start:.1f}s) {q['question'][:60]}")

    meta = {
        "name": args.name,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "top_k": args.top_k,
        "delay_s": args.delay,
        "candidates": CANDIDATES,
        "llm_model": generation.MODEL_NAME,
        "embedding_model": generation.EMBEDDING_MODEL,
        "min_score": generation.MIN_SCORE,
        "require_citations": generation.REQUIRE_CITATIONS,
        "n_questions": len(questions),
    }
    (RESULTS_DIR / f"{args.name}.meta.json").write_text(json.dumps(meta, indent=2) + "\n")

    # Snapshot the chunk texts this run was scored against. Chunk IDs are positional
    # (doc_chunk_0042), so after re-chunking the same ID points at different text;
    # the snapshot keeps old runs re-scorable.
    with CHUNKS_PATH.open(encoding="utf-8") as src, \
         (RESULTS_DIR / f"{args.name}.chunks.jsonl").open("w", encoding="utf-8") as dst:
        for line in src:
            c = json.loads(line)
            dst.write(json.dumps({"chunk_id": c["chunk_id"], "text": c["text"]},
                                 ensure_ascii=False) + "\n")

    get_client().flush()  # send remaining Langfuse traces before exiting
    print(f"\nSaved {out_path.relative_to(ROOT)}")
    print(f"Score it with: .venv/bin/python eval/score.py --name {args.name}")


if __name__ == "__main__":
    main()
