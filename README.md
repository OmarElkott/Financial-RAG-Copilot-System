# Financial RAG Copilot

[![tests](https://github.com/OmarElkott/Financial-RAG-Copilot-System/actions/workflows/tests.yml/badge.svg)](https://github.com/OmarElkott/Financial-RAG-Copilot-System/actions/workflows/tests.yml)

A retrieval-augmented question-answering API over SEC filings and earnings-call transcripts.
Every answer comes with citations to the source text. **When the evidence is weak, the system abstains
instead of guessing.**

It is built for a setting where a wrong number is worse than no answer: in finance,
trustworthiness matters more than coverage. The project is measured against a labeled
evaluation set, and the numbers below come from that set, not from hand-picked examples.

**Corpus:** Apple and Microsoft fiscal-2025 10-Ks and Q4 2025 earnings-call transcripts
(4 documents, 843 chunks).

**Stack:** FastAPI · Qdrant · `BAAI/bge-small-en-v1.5` embeddings · `BAAI/bge-reranker-base`
cross-encoder · Claude Haiku 5.5 · Langfuse tracing · Docker Compose · pytest + GitHub Actions

---

## Highlights

- **Two-stage retrieval:** vector search fetches 30 candidates, and a cross-encoder reranks them down to the top 10.
- **Abstention is a first-class outcome:** layered gates (no results, low score, model refusal,
  no valid citations) return a refusal instead of an unsupported answer.
- **Validated citations:** citation markers are parsed, normalized and mapped back to chunk
  metadata. Out-of-range markers are dropped, and an answer with no valid citation is refused.
- **Evaluation harness:** 40 labeled questions in 6 categories. It measures retrieval (hit@k, recall@k, MRR),
  answer correctness, citation support, abstention accuracy and latency. Retrieval can be
  evaluated for free, with no LLM calls.
- **Evaluation-driven fix:** the baseline showed that most of Apple's 10-K was never
  indexed. After the ingestion fix, retrieval hit@5 went from 75% to 91%
  ([details](#the-evaluation-story-finding-a-silent-ingestion-bug)).
- **Production habits:** structured JSON logs, a request ID on every call, Langfuse spans that
  record scores, timings and the abstain reason, typed request and response models, generic
  500s with details kept in logs, and one-command Docker deployment.

---

## Architecture

```mermaid
flowchart LR
    subgraph Offline["Offline pipeline (pipeline.py --full)"]
        A[Raw SEC HTML<br/>data/raw/tech] -->|ingest.py| B[documents.jsonl]
        B -->|chunking.py<br/>1000 chars, 150 overlap| C[chunks.jsonl]
        C -->|embed.py<br/>bge-small + context header| D[chunks_with_embeddings.jsonl]
        D -->|index_qdrant.py| E[(Qdrant<br/>finance_chunks)]
    end

    subgraph Online["Online request path"]
        U[Client] -->|POST /ask| F[FastAPI<br/>api.py]
        F --> G[retrieval.py]
        G -->|top 30 by cosine| E
        G -->|cross-encoder rerank<br/>keep top_k| H[generation.py]
        H -->|gate: no results / low score| X[Abstain]
        H -->|numbered context| L[Claude Haiku 5.5]
        L --> V{Refused, or no<br/>valid citations?}
        V -->|yes| X
        V -->|no| R[Answer + citations]
    end

    F -.->|spans, scores, timings| T[Langfuse]
    F -.->|JSON logs + request_id| O[stdout]
```

**Offline**, each stage is one file that reads the previous stage's JSONL and writes its own,
so any stage can be inspected or rerun on its own:

| Stage | File | What it does |
|---|---|---|
| Ingest | `src/ingest.py` | Parses the HTML and keeps headings, paragraphs, tables and "leaf" `div`s (SEC inline-XBRL filings put narrative text in `div`s). It drops the hidden XBRL header and infers the ticker, document type and period from the filename |
| Chunk | `src/chunking.py` | `RecursiveCharacterTextSplitter`, 1000 characters with 150 overlap. Chunk IDs are `{document_id}_chunk_{NNNN}` |
| Embed | `src/embed.py` | `bge-small-en-v1.5`. A context header (`company \| doc type \| period`) is prepended to the *embedded* text only |
| Index | `src/index_qdrant.py` | Recreates the `finance_chunks` collection (cosine distance) and upserts in batches. Point IDs are `uuid5(chunk_id)`, so re-indexing is idempotent |

**Online**, `POST /ask` runs `api.py` → `generation.answer_with_citations` → `retrieval.retrieve`:

1. The query gets the BGE query instruction prefix. Qdrant returns 30 candidates, and the
   cross-encoder rescores each `(query, chunk)` pair and keeps the top `top_k` (default 10).
2. Pre-generation gates: abstain if there are no results, or if the top chunk's vector score is below `MIN_SCORE` (0.35).
3. The chunks are numbered `[1]..[n]` into a prompt that requires citations, exact figures, no
   arithmetic and no outside knowledge, plus a fixed refusal sentence for missing evidence.
4. Post-generation gates: abstain if the model gives the refusal sentence, or if the answer has no valid citations.
5. The response carries the answer, its citation metadata, a `request_id` and a Langfuse `trace_id`.

---

## Quickstart

### Option A: Docker (recommended)

You need Docker and an Anthropic API key.

```bash
cp .env.example .env            # then edit .env and set ANTHROPIC_API_KEY=sk-ant-...
docker compose up --build
```

This starts Qdrant (with a persistent named volume) and the API on port 8000. On first start,
the API container indexes Qdrant from the precomputed embeddings in `data/embeddings`. Later
starts reuse the stored index. The embedding and reranker models are baked into the image at
build time. Open the interactive API docs at **http://localhost:8000/docs**.

> Write `.env` as `KEY=value` with no spaces around `=`: Docker's env-file parser rejects them.
> The Langfuse keys (`LANGFUSE_*`) are optional.
> Without them, tracing is disabled and the API still works.

To wipe the index: `docker compose down -v`.

### Option B: Local Python

```bash
python3.10 -m venv .venv && .venv/bin/pip install -r requirements.txt
docker run -d --name qdrant -p 6333:6333 qdrant/qdrant:v1.19.1   # or: docker start qdrant
cp .env.example .env                                              # set ANTHROPIC_API_KEY

.venv/bin/python pipeline.py --reindex   # first run: build the index from data/embeddings
.venv/bin/python pipeline.py             # later runs: start the API on 127.0.0.1:8000 and send a sample question
```

`pipeline.py --full` reruns ingest → chunk → embed → index from the raw HTML.
`--no-sample` skips the sample question. Use `QDRANT_HOST` and `QDRANT_PORT` to point at another Qdrant.

To run the server directly: `PYTHONPATH=src .venv/bin/uvicorn api:app --reload`.

---

## API

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/ask` | Ask a question. Body: `{"query": str (1–1000 chars), "top_k": int (1–20, default 10)}` |
| `GET` | `/health` | Liveness check |
| `GET` | `/docs` | Swagger UI (auto-generated from the Pydantic models) |

### Example: a cited answer

```bash
curl -s -X POST localhost:8000/ask -H 'Content-Type: application/json' \
  -d '{"query": "What were Apple'\''s total net sales in fiscal year 2025?", "top_k": 10}'
```

```json
{
  "answer": "Apple's total net sales in fiscal year 2025 were $416,161 million [1].",
  "citations": [
    {
      "chunk_id": "aapl_10-k_2025_Apple_10-K_2025_chunk_0026",
      "document_id": "aapl_10-k_2025_Apple_10-K_2025",
      "source_uri": "Apple_10-K_2025.html",
      "ticker": "AAPL",
      "document_type": "10-K",
      "fiscal_period": "2025"
    }
  ],
  "abstained": false,
  "retrieved_chunks": 10,
  "request_id": "6f1c…",
  "trace_id": "bb53…",
  "latency_ms": 3200.0
}
```

This output is illustrative: the figure and chunk are real, but the wording, cited chunks and
latency vary between runs, because the model uses adaptive thinking and isn't exactly deterministic.

### Example: an abstention

A question about a company that isn't in the corpus:

```bash
curl -s -X POST localhost:8000/ask -H 'Content-Type: application/json' \
  -d '{"query": "What was Google Cloud'\''s revenue in 2025?"}'
```

```json
{
  "answer": "I do not have enough evidence in the indexed documents to answer that reliably.",
  "citations": [],
  "abstained": true,
  "retrieved_chunks": 10,
  "request_id": "a91e…",
  "trace_id": "4c07…",
  "latency_ms": 2900.0
}
```

On an error, the API returns a generic message with an `X-Request-ID` header. The stack trace stays in the logs, under that ID.

---

## Evaluation

The full method, label format and metric definitions are in [`eval/README.md`](eval/README.md).

**Question set:** 40 hand-labeled questions in six categories, chosen to probe specific failure
modes:

| Category | n | What it tests | Expected behavior |
|---|---|---|---|
| `answerable_table` | 12 | Figures from financial tables | Answer |
| `answerable_narrative` | 10 | Risk factors, MD&A prose | Answer |
| `cross_company` | 4 | Apple vs. Microsoft comparisons (two pieces of evidence) | Answer |
| `partial` | 3 | Only part of the question is in the documents | Answer the supported part |
| `unanswerable` | 8 | Other companies, forecasts, missing data | Abstain |
| `ambiguous` | 3 | No company named | Abstain, or answer for both |

Evidence is labeled as **verbatim quotes**, not chunk IDs, so the labels survive re-chunking.
Scoring is deterministic string matching. Running a question set and scoring it are separate steps, so
a metric can be changed and rescored without calling the LLM again.

```bash
.venv/bin/python eval/retrieval_eval.py              # retrieval only: free, about 1 minute
.venv/bin/python eval/run_eval.py --name my_change   # full run: 40 LLM calls, a few cents
.venv/bin/python eval/score.py --name my_change      # writes eval/results/my_change_report.md
```

### The evaluation story: finding a silent ingestion bug

The first full run ([`baseline_report.md`](eval/results/baseline_report.md)) measured the
system before any tuning. Narrative questions about Apple's 10-K scored only **40% correct**,
and the report flagged 8 questions whose evidence was in **no indexed chunk at all**.

The cause: Apple's 10-K is an inline-XBRL filing with **no `<p>` tags**, because its prose lives in
`<div>`s. The ingester only read `p`, headings and tables, so about 84% of the filing (risk
factors, MD&A) was silently dropped. The fix extracts "leaf" `div`s (no nested blocks, not inside
a table) and drops the hidden XBRL header. The index grew from 588 to 843 chunks.

Retrieval before and after the fix, on the same 40 questions:

| Metric | Baseline | After ingestion fix |
|---|---|---|
| Questions with evidence missing from the index | 8 | **0** |
| hit@1 | 40.6% | 43.8% |
| hit@3 | 68.8% | **84.4%** |
| hit@5 | 75.0% | **90.6%** |
| hit@10 | 78.1% | **93.8%** |
| recall@10 | 75.0% | **89.1%** |
| MRR@10 | 0.544 | **0.637** |

Retrieval and generation were left untouched, so the gain comes entirely from data quality.

### Baseline answer quality

From the baseline run, before the ingestion fix. It used the earlier LLM, `gpt-oss-20b` via Groq.

| Metric | Baseline |
|---|---|
| Answer correctness (all questions) | 71.1% |
| Abstention accuracy | 85.7% |
| False answer rate (unanswerable but answered) | **0.0%** |
| False abstain rate (answerable but abstained) | 17.2% |
| Citation support (answered questions) | 77.8% |
| Retrieval latency, p50 | 0.69 s |

The key trust metric is the **0% false answer rate**: the system never answered a question it
couldn't support. Most of its errors were abstentions on questions whose evidence had never been
indexed, which the ingestion fix addresses.

> **Pending:** a full answer-quality rerun with Claude Haiku 5.5 on the fixed index.
> The baseline's ~21 s generation latency was mostly rate-limit retries on Groq's free tier, not
> model time. A later interrupted rerun without those waits had a median generation time of 0.8 s.

---

## Design decisions and trade-offs

**Two-stage retrieval (bi-encoder → cross-encoder).** The bi-encoder embeds queries and chunks
separately, which is fast but coarse. The cross-encoder reads the query and the chunk together,
which is more accurate but costs one model call per pair. Running it on 30 candidates rather
than all 843 chunks gets most of the precision at a small fraction of the cost, at about 0.7 s
of retrieval time per query on CPU. The eval reports `hit@candidates` next to `hit@k`, so a miss can be
blamed on the right stage: vector search or reranking.

**A context header in the embedding, not in the prompt.** Both 10-Ks contain near-identical
boilerplate. Prepending `Apple | 10-K | 2025` to the *embedded* text lets "Apple's revenue" land
on Apple's chunks. The stored `text` stays clean, so the LLM reads the original wording and
citations quote the source.

**Layered abstention.** Each gate catches a different failure: empty retrieval, off-topic
queries (low score), on-topic questions the documents can't answer (model refusal), and answers
that aren't grounded (no valid citations). The eval showed something important: on-topic but
unanswerable questions get vector scores (0.66–0.77) just as high as answerable ones. A score
threshold alone can't tell them apart. **The LLM's refusal is the real answerability gate**, and
the score gate only catches clearly off-topic queries.

**Hard rules in the prompt.** The model must quote figures exactly as written and must not
do arithmetic. Financial answers fail most visibly through invented or miscomputed numbers, so
the system refuses rather than derive a total. The trade-off is coverage: the system won't
compute a growth rate it could have worked out.

**String-match scoring instead of an LLM judge.** It's deterministic, free and auditable: every
point can be traced to a matched string. The cost is that a correct paraphrase without a
labeled key fact counts as wrong. Key facts list several accepted formats (`416,161`,
`416.2 billion`) to reduce this.

**Quote-based evidence labels.** Chunk IDs are positional and change whenever chunking changes.
Labeling evidence as text quotes meant the same labels still worked after the ingestion fix
reshuffled every chunk. Without that, there would be no before/after comparison.

**Claude Haiku 5.5 at low effort.** This is the cheapest Claude model. The task is extractive
reading with citations, not open-ended reasoning, so a small model is enough. A full eval
run costs a few cents. If the eval shows a quality drop, effort can be raised.

**Precomputed embeddings shipped with the image.** The Docker container indexes Qdrant from
`data/embeddings` on first start instead of re-embedding. This makes startup fast and
reproducible. The trade-off is a larger repo and image.

---

## Observability

- **Structured logs:** a JSON formatter on the root logger. Every `/ask` logs `request_id`,
  scores, the abstain reason, citation count and per-stage timings.
- **Tracing:** Langfuse spans on retrieval (including reranking), generation and citation
  extraction, with token usage, top vector and rerank scores, and the abstain reason. The response includes the
  `trace_id`, so any answer can be traced back to the exact chunks it saw.
- **Request IDs:** generated per request, returned in the body (or in `X-Request-ID` on errors)
  and propagated into the trace metadata.

---

## Testing

```bash
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/python -m pytest
```

28 tests cover ingestion, citation parsing and normalization, each abstention gate, and the API
contract (validation, error handling, request IDs). `tests/conftest.py` stubs retrieval and the
LLM call, so the suite runs in a few seconds without Qdrant, models, network or an API key. It
runs on every push via GitHub Actions.

---

## Project structure

```
├── pipeline.py              # orchestrates the offline stages and starts the API
├── src/
│   ├── ingest.py            # HTML → documents.jsonl
│   ├── chunking.py          # → chunks.jsonl
│   ├── embed.py             # → chunks_with_embeddings.jsonl
│   ├── index_qdrant.py      # → Qdrant collection
│   ├── retrieval.py         # vector search + cross-encoder rerank
│   ├── generation.py        # gates, prompt, LLM call, citation extraction
│   ├── api.py               # FastAPI app
│   └── logging_config.py    # JSON logging
├── eval/                    # question set, runner, scorer, retrieval eval, results
├── tests/                   # pytest suite
├── data/                    # raw HTML and each pipeline stage's output
├── docs/                    # Claude API setup, project review
├── Dockerfile, docker-compose.yml
└── requirements.txt, requirements-dev.txt
```

---

## Limitations

- **Small corpus and small eval set.** There are 4 documents and 40 questions, so one question
  is worth 2.5 percentage points and small differences are noise.
- **Metadata comes from filenames.** The ticker, document type and period are parsed from names like
  `Apple_ETC_Q4_2025.html`, so a new company or file layout needs code changes.
- **Fiscal calendars aren't aligned.** Both earnings calls are labeled `Q4_2025`, but Apple's
  fiscal Q4 ends in September and Microsoft's in June. The system doesn't reconcile them.
- **No company filter in retrieval.** The context header and reranker handle "Apple vs.
  Microsoft" in practice, but nothing enforces it. A query about Apple can retrieve Microsoft chunks.
- **Partial-refusal blind spot.** The refusal gate only matches answers that *start* with the
  refusal sentence. An answer that gives one figure and then says it can't find another is
  treated as a normal answer.
- **Runs aren't repeatable.** Claude Haiku 5.5 uses adaptive thinking and doesn't accept a
  custom temperature, so the same question can get slightly different wording.
- **Single-turn, synchronous.** There's no conversation memory, streaming or caching. The
  models load at import time, so the API takes about 30 s to start.

## Future work

Ranked by expected impact, each to be measured against the eval before it is kept:

1. **Fix the remaining ingestion issues:** decode Windows-1252 properly (apostrophes are currently
   dropped), avoid indexing table cells twice, and keep paragraph and table-row breaks so the
   splitter can respect structure.
2. **Filter by company and period** in retrieval, using metadata extracted from the query.
3. **Add an LLM-as-judge** next to string matching, calibrated against the existing labels.
4. **Detect partial refusals**, and return the cited text snippet with each citation.
5. **Calibrate the abstention gate** on the reranker score, which separates relevant from irrelevant
   chunks better than the vector score.
