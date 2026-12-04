"""Score a saved evaluation run (no models or API calls needed).

Reads eval/results/<name>.jsonl (written by run_eval.py), compares it with the labels in
eval/questions.jsonl, and writes:
    eval/results/<name>_summary.json   machine-readable metrics
    eval/results/<name>_report.md      human-readable report (also printed)

All checks are deterministic string matching (no LLM judge), so scores are cheap,
reproducible and explainable. The trade-off is that a correct paraphrase that doesn't
contain a labeled key fact is scored as wrong.

Usage:
    .venv/bin/python eval/score.py --name baseline
"""

import argparse
import json
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
QUESTIONS_PATH = ROOT / "eval" / "questions.jsonl"
CHUNKS_PATH = ROOT / "data" / "chunks" / "chunks.jsonl"
RESULTS_DIR = ROOT / "eval" / "results"

K_VALUES = (1, 3, 5, 10)
MIN_SCORE = 0.35  # copy of generation.MIN_SCORE, for the gate analysis (kept here so scoring needs no models)

# Expected behaviour per category: True = should abstain, False = should answer,
# None = either is acceptable (ambiguous questions: abstain, or give both companies' figures).
EXPECT_ABSTAIN = {
    "answerable_table": False,
    "answerable_narrative": False,
    "cross_company": False,
    "partial": False,      # should answer the part that is in the documents
    "unanswerable": True,
    "ambiguous": None,
}


# ---------- matching helpers ----------

def norm_quote(text: str) -> str:
    """For evidence quotes vs chunk text: keep only letters and digits.
    Robust to the spacing in flattened tables and to characters dropped at ingestion."""
    return re.sub(r"[^a-z0-9]", "", text.lower())


def norm_answer(text: str) -> str:
    """For key facts vs the answer: lowercase, unify dashes, drop all whitespace,
    so '18 %' matches '18%' and 'single‑source' (non-breaking hyphen) matches 'single-source'."""
    text = re.sub(r"[‐-―−]", "-", text.lower())
    return re.sub(r"\s+", "", text)


def contains_group(text_norm: str, group: list[str], normalizer) -> bool:
    """A group is a list of acceptable alternatives; one match is enough."""
    return any(normalizer(alt) in text_norm for alt in group)


FIGURE = re.compile(r"\d{1,3}(?:,\d{3})+")  # comma-formatted figures such as 416,161


def quote_in_chunk(quote: str, chunk: tuple[str, str]) -> bool:
    """A chunk is evidence for a quote if it contains the quote, or the first exact
    figure in the quote. 10-Ks repeat the same number in several tables (MD&A, income
    statement, notes), and the labels list only one of them, so any table stating the
    exact figure counts."""
    text_norm, raw = chunk
    if norm_quote(quote) in text_norm:
        return True
    figure = FIGURE.search(quote)
    return bool(figure) and re.search(rf"(?<![\d,]){re.escape(figure.group())}(?![\d]|,\d)", raw) is not None


# ---------- per-question scoring ----------

def score_question(q: dict, r: dict, chunks: dict[str, tuple[str, str]]) -> dict:
    groups = q["evidence_quotes"]          # one group per piece of evidence needed
    facts = q["key_facts"]                 # one group per fact the answer must contain
    expect_abstain = EXPECT_ABSTAIN[q["category"]]
    candidates = r["candidates"]
    top_k = r["top_k"]

    def groups_in(chunk_ids):
        found = [chunks[cid] for cid in chunk_ids if cid in chunks]
        return [any(quote_in_chunk(quote, c) for c in found for quote in g) for g in groups]

    # Retrieval: is each evidence group in the top-k chunks?
    ids = [c["chunk_id"] for c in candidates]
    found_at = {str(k): groups_in(ids[:k]) for k in K_VALUES}
    found_at["candidates"] = groups_in(ids)  # all reranked candidates (30)
    first_rank = next((i for i, cid in enumerate(ids[:top_k], start=1)
                       if any(groups_in([cid]))), None)

    # Answer correctness: every key-fact group must appear in the answer.
    answer_norm = norm_answer(r["answer"])
    fact_hits = [contains_group(answer_norm, g, norm_answer) for g in facts]
    all_facts = bool(facts) and all(fact_hits)
    if q["category"] == "unanswerable":
        correct = r["abstained"]
    elif q["category"] == "ambiguous":
        correct = r["abstained"] or all_facts
    else:
        correct = (not r["abstained"]) and all_facts

    # Citation support: do the cited chunks contain all the labeled evidence?
    citation_supported = None
    if groups and not r["abstained"]:
        citation_supported = all(groups_in(r["citations"]))

    # Known issue: the gate uses the vector score of the rerank-top chunk.
    # Compare with the max vector score over all candidates.
    gate_score = candidates[0]["score"] if candidates else None
    max_score = max((c["score"] for c in candidates), default=None)
    gate_differs = (gate_score is not None
                    and (gate_score < MIN_SCORE) != (max_score < MIN_SCORE))

    return {
        "id": q["id"],
        "category": q["category"],
        "abstained": r["abstained"],
        "abstain_reason": r.get("abstain_reason"),
        "expect_abstain": expect_abstain,
        "abstention_correct": None if expect_abstain is None else r["abstained"] == expect_abstain,
        "answer_correct": correct,
        "fact_coverage": (sum(fact_hits) / len(facts)) if facts else None,
        "citation_supported": citation_supported,
        "n_evidence_groups": len(groups),
        "evidence_in_index": all(groups_in(list(chunks))) if groups else None,
        "groups_found_at": found_at,
        "first_relevant_rank": first_rank,
        "gate_score": gate_score,
        "max_vector_score": max_score,
        "top_rerank_score": candidates[0]["rerank_score"] if candidates else None,
        "gate_differs_with_max_score": gate_differs,
        "timings": r.get("timings", {}),
    }


# ---------- aggregation ----------

def mean(values):
    values = [v for v in values if v is not None]
    return round(sum(values) / len(values), 3) if values else None


def percentile(values, p):
    values = sorted(v for v in values if v is not None)
    if not values:
        return None
    if len(values) == 1:
        return values[0]
    return round(statistics.quantiles(values, n=100, method="inclusive")[p - 1], 1)


def retrieval_metrics(rows):
    """hit@k: at least one evidence group in top k. recall@k: share of groups in top k.
    MRR: 1 / rank of the first relevant chunk in the top_k the LLM sees (0 if none)."""
    out = {"n": len(rows)}
    for k in (*map(str, K_VALUES), "candidates"):
        out[f"hit@{k}"] = mean([float(any(s["groups_found_at"][k])) for s in rows])
        out[f"recall@{k}"] = mean([sum(s["groups_found_at"][k]) / s["n_evidence_groups"]
                                   for s in rows])
    out["mrr"] = mean([1 / s["first_relevant_rank"] if s["first_relevant_rank"] else 0.0
                       for s in rows])
    return out


def summarize(scored):
    with_evidence = [s for s in scored if s["n_evidence_groups"]]
    indexed = [s for s in with_evidence if s["evidence_in_index"]]
    labeled = [s for s in scored if s["expect_abstain"] is not None]
    should_answer = [s for s in scored if s["expect_abstain"] is False]
    should_abstain = [s for s in scored if s["expect_abstain"] is True]
    answered_with_ev = [s for s in with_evidence if not s["abstained"]]

    by_category = {}
    for cat in EXPECT_ABSTAIN:
        rows = [s for s in scored if s["category"] == cat]
        if rows:
            by_category[cat] = {
                "n": len(rows),
                "answer_correct": mean([float(s["answer_correct"]) for s in rows]),
                "abstain_rate": mean([float(s["abstained"]) for s in rows]),
                "hit@5": mean([float(any(s["groups_found_at"]["5"])) for s in rows
                               if s["n_evidence_groups"]]),
            }

    def timing(key):
        vals = [s["timings"].get(key) for s in scored]
        vals = [v for v in vals if v is not None]
        avg = round(sum(vals) / len(vals), 1) if vals else None
        return {"mean": avg, "p50": percentile(vals, 50), "p95": percentile(vals, 95)}

    return {
        "n_questions": len(scored),
        "retrieval_all": retrieval_metrics(with_evidence),
        "retrieval_evidence_indexed": retrieval_metrics(indexed),
        "ingestion_gap": sorted(s["id"] for s in with_evidence if not s["evidence_in_index"]),
        "answer_correct": mean([float(s["answer_correct"]) for s in scored]),
        "fact_coverage_when_answered": mean([s["fact_coverage"] for s in scored
                                             if not s["abstained"] and s["fact_coverage"] is not None]),
        "citation_support": mean([float(s["citation_supported"]) for s in answered_with_ev]),
        "citation_support_n": len(answered_with_ev),
        "abstention_accuracy": mean([float(s["abstention_correct"]) for s in labeled]),
        "false_abstain_rate": mean([float(s["abstained"]) for s in should_answer]),
        "false_answer_rate": mean([float(not s["abstained"]) for s in should_abstain]),
        "abstain_reasons": dict(Counter(s["abstain_reason"] for s in scored if s["abstained"])),
        "by_category": by_category,
        "latency_ms": {k: timing(k) for k in ("total_ms", "retrieval_ms", "generation_ms")},
        "gate_analysis": {
            "min_score": MIN_SCORE,
            "questions_where_gate_differs": [s["id"] for s in scored
                                             if s["gate_differs_with_max_score"]],
            "low_score_abstentions": [s["id"] for s in scored
                                      if s["abstain_reason"] == "low_score"],
        },
    }


# ---------- report ----------

def pct(x):
    return "n/a" if x is None else f"{x * 100:.1f}%"


def render_report(name, meta, summary, scored, errors):
    lines = [f"# Evaluation report: `{name}`", ""]
    if meta:
        lines += [f"- Run at: {meta.get('created_at')} (commit `{meta.get('git_commit')}`)",
                  f"- LLM: `{meta.get('llm_model')}`, embeddings: `{meta.get('embedding_model')}`, "
                  f"top_k={meta.get('top_k')}, candidates={meta.get('candidates')}, "
                  f"MIN_SCORE={meta.get('min_score')}", ""]
    lines += [f"Questions scored: {summary['n_questions']}"
              + (f" (errors, not scored: {', '.join(errors)})" if errors else ""), ""]

    lines += ["## Headline metrics", "",
              "| Metric | Value |", "|---|---|",
              f"| Answer correctness (all questions) | {pct(summary['answer_correct'])} |",
              f"| Abstention accuracy | {pct(summary['abstention_accuracy'])} |",
              f"| False abstain rate (answerable, abstained) | {pct(summary['false_abstain_rate'])} |",
              f"| False answer rate (unanswerable, answered) | {pct(summary['false_answer_rate'])} |",
              f"| Citation support (answered, n={summary['citation_support_n']}) | {pct(summary['citation_support'])} |",
              f"| Key-fact coverage when answered | {pct(summary['fact_coverage_when_answered'])} |",
              ""]

    lines += ["## Retrieval", "",
              "| Subset | n | hit@1 | hit@3 | hit@5 | hit@10 | hit@candidates | recall@5 | recall@10 | MRR |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for label, key in (("All questions with evidence", "retrieval_all"),
                       ("Evidence present in index", "retrieval_evidence_indexed")):
        m = summary[key]
        lines.append(f"| {label} | {m['n']} | {pct(m['hit@1'])} | {pct(m['hit@3'])} | "
                     f"{pct(m['hit@5'])} | {pct(m['hit@10'])} | {pct(m['hit@candidates'])} | "
                     f"{pct(m['recall@5'])} | {pct(m['recall@10'])} | {m['mrr']} |")
    lines += ["", f"Ingestion gap (evidence not in any indexed chunk): "
                  f"{', '.join(summary['ingestion_gap']) or 'none'}", ""]

    lines += ["## By category", "",
              "| Category | n | Answer correct | Abstain rate | hit@5 |", "|---|---|---|---|---|"]
    for cat, m in summary["by_category"].items():
        lines.append(f"| {cat} | {m['n']} | {pct(m['answer_correct'])} | "
                     f"{pct(m['abstain_rate'])} | {pct(m['hit@5'])} |")
    lines.append("")

    lines += ["## Latency (ms)", "", "| Stage | mean | p50 | p95 |", "|---|---|---|---|"]
    for stage, t in summary["latency_ms"].items():
        lines.append(f"| {stage} | {t['mean']} | {t['p50']} | {t['p95']} |")
    lines.append("")

    g = summary["gate_analysis"]
    lines += ["## Abstention gate analysis", "",
              f"Abstain reasons: {summary['abstain_reasons'] or 'none'}", "",
              f"The gate compares MIN_SCORE={g['min_score']} with the vector score of the "
              f"rerank-top chunk. Questions where using the max vector score instead would "
              f"change the gate decision: {', '.join(g['questions_where_gate_differs']) or 'none'}.",
              ""]

    lines += ["## Per question", "",
              "| id | category | abstained (reason) | correct | facts | citations ok | first rank | gate score | max score |",
              "|---|---|---|---|---|---|---|---|---|"]
    for s in scored:
        reason = f"yes ({s['abstain_reason']})" if s["abstained"] else "no"
        cit = {None: "-", True: "yes", False: "no"}[s["citation_supported"]]
        facts = "-" if s["fact_coverage"] is None else f"{s['fact_coverage']:.2f}"
        lines.append(f"| {s['id']} | {s['category']} | {reason} | "
                     f"{'yes' if s['answer_correct'] else 'no'} | {facts} | {cit} | "
                     f"{s['first_relevant_rank'] or '-'} | {s['gate_score']:.3f} | "
                     f"{s['max_vector_score']:.3f} |")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Score a saved evaluation run.")
    parser.add_argument("--name", default="baseline", help="Run name under eval/results/")
    args = parser.parse_args()

    questions = {q["id"]: q for q in map(json.loads, QUESTIONS_PATH.open(encoding="utf-8"))}
    # Prefer the chunk snapshot saved with the run (see run_eval.py); fall back to the
    # live chunks for runs made before snapshots existed.
    snapshot = RESULTS_DIR / f"{args.name}.chunks.jsonl"
    chunks_path = snapshot if snapshot.exists() else CHUNKS_PATH
    chunks = {c["chunk_id"]: (norm_quote(c["text"]), c["text"])
              for c in map(json.loads, chunks_path.open(encoding="utf-8"))}
    results = [json.loads(line) for line in (RESULTS_DIR / f"{args.name}.jsonl").open(encoding="utf-8")]
    meta_path = RESULTS_DIR / f"{args.name}.meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}

    errors = [r["id"] for r in results if "error" in r]
    scored = [score_question(questions[r["id"]], r, chunks) for r in results if "error" not in r]
    summary = summarize(scored)
    summary["errors"] = errors
    summary["meta"] = meta

    (RESULTS_DIR / f"{args.name}_summary.json").write_text(
        json.dumps({"summary": summary, "per_question": scored}, indent=2) + "\n")
    report = render_report(args.name, meta, summary, scored, errors)
    (RESULTS_DIR / f"{args.name}_report.md").write_text(report)
    print(report)


if __name__ == "__main__":
    main()
