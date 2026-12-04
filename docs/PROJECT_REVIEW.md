# Project Review: Financial RAG Copilot

_Reviewed 2026-11-21 on branch `observability-draft`, including uncommitted changes._

> **Status as of 2026-12-03.** This is a point-in-time review, kept as a development log. Since then:
> - **Fixed:** finding 1 (Apple 10-K ingestion: 588 → 843 chunks; retrieval hit@10 78.1% → 93.8%), the
>   "Before you build evaluation" steps (baseline tied to a commit, quote-based labels), pinned
>   `requirements.txt`, configurable Qdrant host/port, `index_qdrant.py` now has a `main()`.
> - **Changed:** the LLM is now Claude Haiku 5.5 instead of Groq. The Anthropic SDK retries 429/5xx
>   with backoff, which addresses the retry note in finding 7.
> - **Still open:** findings 2–6, and the remaining notes in finding 7. They are listed under
>   *Limitations* and *Future work* in the [README](../README.md).

## Overall verdict

This is a solid, well-scoped portfolio project. Its design choices are easy to defend in an interview. The online path (retrieve → rerank → gated generation → validated citations → typed API) is better than most RAG demos because it treats **abstention as a first-class outcome**, not an afterthought. The observability work (JSON logs, request IDs, Langfuse spans with abstain reasons) is ahead of where most capstones stop.

The biggest risk is not in the code you've been focusing on. It's in **ingestion**: a large share of the Apple 10-K never reaches the index (details below). Evaluation is the right next step. It's what will surface problems like this one and turn them into a measurable before/after story.

---

## What's working well

| Area | Why it's good | Interview angle |
|---|---|---|
| Stage-per-file pipeline with JSONL hand-offs | Each stage can be inspected and rerun on its own | "I can debug any stage by reading its output file." |
| Context header embedded, clean text stored | Disambiguates near-identical sentences across companies without polluting the prompt | Shows you understand the gap between what gets embedded and what the LLM reads |
| Two-stage retrieval (bi-encoder 30 → cross-encoder top_k) | The standard recall-then-precision pattern | Easy to explain the trade-off: cost and latency vs. ranking quality |
| Layered abstention gates | No results / low score / model refusal / no valid citations | "Trustworthiness over coverage" is enforced in code, not only in the prompt |
| Citation normalization (`【1】`, `[1, 2]`) and out-of-range index filtering | Handles real model quirks | Shows you looked at actual outputs |
| Deterministic point IDs (`uuid5(chunk_id)`) | Re-indexing is idempotent | Small detail that signals care |
| API hygiene | Pydantic limits on `query`/`top_k`, whitespace rejection, generic 500s with `X-Request-ID`, details kept in logs | Production habits |
| `pipeline.py` modes (`--full` / `--reindex` / default) | Startup no longer re-embeds everything | Good developer experience |
| `.claude/settings.json` denies reading `.env` | Secrets hygiene | — |

---

## Findings, in priority order

### 1. Critical: the Apple 10-K is mostly missing from the index

`ingest.py` only extracts `h1/h2/h3/p/table` tags. The Apple 10-K HTML has **no `<p>` tags at all**: its prose is in `<div>`/`<span>`. I measured:

| Document | Text extracted | Full page text | Block types captured |
|---|---|---|---|
| Apple 10-K | **35,660 chars** | ~219,600 chars | tables only (54) |
| Microsoft 10-K | 331,212 chars | ~346,700 chars | p + table |

About **84% of the Apple 10-K text (risk factors, MD&A narrative and so on) is never indexed**. That leaves 44 chunks for Apple's annual report and 423 for Microsoft's. Any Apple 10-K question that isn't answered by a table will abstain or answer from the wrong source.

### 2. High: apostrophes and other characters are silently dropped

The SEC files are Windows-1252 encoded (`Microsoft\x92s`), but `ingest.py` reads them as UTF-8 with `errors="ignore"`. The result is text like "Microsofts computing environments" and "Boards oversight". This hurts embedding and reranking a little, and it hurts exact-quote citation checks more. Curly quotes and em/en dashes are likely affected too. Dropped dashes matter in financial tables.

### 3. Medium: table text is duplicated

In the Microsoft 10-K, 18,108 of 19,436 `<p>` tags sit **inside** tables. `find_all(["p", "table"])` returns both the table and its nested `<p>` children, so table content is indexed twice: once flattened as a whole table and once as individual cells. This wastes candidate slots in the top 30, and near-duplicate chunks can crowd out other evidence.

### 4. Medium: document structure is lost before chunking

`full_text` is joined with `" "`, so the splitter's `"\n\n"` and `"\n"` separators never fire. Every chunk boundary falls on `". "` or a space, and tables become one long run of numbers with no row structure. That's why chunks start mid-sentence (e.g. `". Our CISO has…"`). Joining blocks with `"\n\n"` would let the splitter respect section and paragraph boundaries. Keeping rows on separate lines would make table figures readable to the LLM.

### 5. Medium: known gate issue, plus one you may not have listed

- **Already listed:** `MIN_SCORE` is checked against the *vector* score of the *rerank-top* chunk. Evaluation should record both the max vector score and the top rerank score for each question, so you can later compare three gate options on the same data.
- **New:** the prompt tells the model to "say you cannot find it" for missing figures, but the refusal check only matches answers that **start with** `"i do not have enough evidence"`. A partial answer such as "Revenue was X [1]. I cannot find the margin." passes as a normal answer. Your evaluation should include questions where only part of the answer is in the documents.

### 6. Low: fiscal-period labels hide a real-world difference

Both earnings calls are labelled `Q4_2025`, but Apple's fiscal Q4 ends in September and Microsoft's ends in June. That's fine for now, but it's a good limitation to state in the README. An interviewer in finance will notice.

### 7. Low: smaller code notes

- `AskResponse` drops `abstain_reason`, `top_score` and `timings`. Evaluation and the demo both want them, so consider an optional debug field.
- Citations return IDs only, without the cited text. Citation-support scoring needs the chunk text, so evaluation will have to look it up or the API should return a snippet.
- Langfuse metadata key `requestid` vs. `request_id` everywhere else.
- `index_qdrant.py` does all its work at import time and has no `main()`, unlike the other stages.
- No retry or backoff around the Groq call. One transient 429 becomes a 500.
- The sample question "Which product category had the largest revenue?" doesn't name a company, so it's a weak demo query. It's actually a good *evaluation* question for ambiguity.
- Retrieval has no company filter, so "Apple revenue" can pull Microsoft chunks. The context header helps. A ticker filter is a possible later improvement, but not during the baseline.

---

## Before you build evaluation

1. **Commit the current working tree first.** The chunk-size change (500→1000/150), the embed header, `top_k` 5→10 and the regenerated data are all uncommitted. Your baseline should be tied to a commit hash, so you can say "baseline = commit X".
2. **Decide: fix ingestion before or after the baseline?** Your rule is "measure the system as it is today", so I'd recommend **baseline first, then fix**. Make sure the question set includes Apple 10-K *narrative* questions (risk factors, MD&A). The baseline will show those failing. After fixing findings 1–4 you rerun and show the gain. That gives you a concrete, honest interview story: *"evaluation caught that 84% of one filing was never indexed."*
3. **Design the question set to cover the failure modes above:** questions per document, table-figure vs. narrative questions, cross-company questions, unanswerable questions, partially answerable questions, and ambiguous questions with no company named.
4. **Label gold `chunk_id`s carefully.** Chunk IDs change whenever chunking changes, so retrieval metrics tied to chunk IDs break after you fix ingestion. Consider labelling gold evidence as a **text span or quote** and matching chunks that contain it. That way the labels survive re-chunking.

---

## Roadmap check

Your order (evaluation → Docker → docs/demo) is right. Two small additions:

- A `requirements.txt` with pinned versions is a prerequisite for Docker anyway. Do it as the first Docker step.
- Making the Qdrant host/port environment variables touches `retrieval.py`, `index_qdrant.py` and `pipeline.py`. Do it at the start of the Docker phase, not during evaluation.

## Bottom line

The architecture and engineering habits are strong and easy to defend. The weak link is data quality at ingestion, which is common and fixable. Building the evaluation next will catch exactly this kind of problem. Get the baseline, fix ingestion, and show the improvement with numbers.
