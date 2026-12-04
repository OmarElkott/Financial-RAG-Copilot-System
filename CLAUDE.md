# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

Finance RAG copilot over SEC filings and earnings-call transcripts (Apple/Microsoft 10-K and Q4 2025 earnings calls in `data/raw/tech/*.html`). It exposes a FastAPI `/ask` endpoint that returns a cited answer or abstains.

## Running

Use the project venv (`.venv/`). Dependencies are pinned in `requirements.txt` (test-only ones in `requirements-dev.txt`). There is no linter config.

Prerequisites:
- Qdrant must be running on `localhost:6333` (Docker container named `qdrant`: `docker start qdrant`). Override it with `QDRANT_HOST` / `QDRANT_PORT`.
- `.env` at the repo root must define `ANTHROPIC_API_KEY`. `generation.py` raises on import without it, so the API won't start. Langfuse credentials (`LANGFUSE_*`) are also read from the environment for tracing.

```bash
python pipeline.py              # use the existing Qdrant index, start the API on 127.0.0.1:8000, send a sample question
python pipeline.py --reindex    # rebuild the Qdrant collection from data/embeddings
python pipeline.py --full       # rerun ingest -> chunking -> embed -> index
python pipeline.py --no-sample  # skip the sample question
```

Modules in `src/` import each other by bare name (`from retrieval import retrieve`), so `src/` must be on `PYTHONPATH`. To run a stage or the server directly:

```bash
PYTHONPATH=src python -m ingest          # or chunking / embed / index_qdrant
PYTHONPATH=src uvicorn api:app --reload
curl -X POST localhost:8000/ask -H 'Content-Type: application/json' -d '{"query":"...", "top_k":10}'
```

Tests: `.venv/bin/python -m pytest` (also run by GitHub Actions in `.github/workflows/tests.yml`). `tests/conftest.py` stubs the `retrieval` module and sets a dummy `ANTHROPIC_API_KEY`, so tests need no Qdrant, models or network; the LLM call is monkeypatched per test.

Evaluation (see `eval/README.md`). A full run costs about 40 LLM calls; scoring is offline. `retrieval_eval.py` measures retrieval only and is free:

```bash
.venv/bin/python eval/run_eval.py --name my_change   # -> eval/results/my_change.jsonl
.venv/bin/python eval/score.py --name my_change      # -> my_change_report.md; compare with baseline_report.md
.venv/bin/python eval/retrieval_eval.py              # hit@k / recall@k / MRR, no LLM calls
```

Docker: `docker compose up --build` starts Qdrant (named volume `qdrant_storage`) and the API on port 8000. Secrets come from `.env` via `env_file`. Docker's env-file parser rejects spaces around `=`, so write `KEY=value`. On first start the API container runs `pipeline.py --index-only`, which indexes Qdrant from `data/embeddings` only when the collection is empty. The models are downloaded at build time. The image uses CPU-only torch.

## Architecture

The offline pipeline has one stage per file. Each stage reads the previous stage's JSONL and writes its own:

1. `ingest.py`: raw HTML → `data/processed/documents.jsonl`. Ticker, company, document type (`10-K` or `ETC`) and fiscal period are inferred from the **filename** (e.g. `Apple_ETC_Q4_2025.html`), so new source files must follow that naming pattern or `extract_metadata` needs extending. Text comes from `h1-h3`, `p`, `table` and "leaf" `div`s (no nested block tags, not inside a table): SEC inline-XBRL filings such as Apple's 10-K put narrative in `div`s, not `p`. The hidden `ix:header` XBRL block is dropped.
2. `chunking.py` → `data/chunks/chunks.jsonl`. Uses `RecursiveCharacterTextSplitter` (1000 chars, 150 overlap). Chunk IDs are `{document_id}_chunk_{NNNN}`.
3. `embed.py` → `data/embeddings/chunks_with_embeddings.jsonl`. Embeds with `BAAI/bge-small-en-v1.5`. A context header (`company | doc type | period`) is prepended to the embedded text only, so the stored `text` stays clean for prompts.
4. `index_qdrant.py`: `main()` **drops and recreates** the `finance_chunks` collection (cosine distance) and upserts in batches. Point IDs are `uuid5(chunk_id)`.

The online path is `api.py` → `generation.answer_with_citations` → `retrieval.retrieve`:
- **Retrieval** prefixes the query with the BGE query instruction, fetches 30 candidates from Qdrant, reranks them with the `BAAI/bge-reranker-base` cross-encoder, and returns `top_k`. Each chunk keeps both `score` (vector) and `rerank_score`.
- **Abstention gates** in `generation.py`: no results; top chunk's *vector* `score` < `MIN_SCORE` (0.35), measured on the rerank-ordered list; the model's answer starts with the refusal phrase; or no valid citations when `REQUIRE_CITATIONS` is set. When `retrieve_chunks` abstains it returns a dict instead of a list, and callers branch on `isinstance(retrieved, dict)`.
- **Generation** calls Claude Haiku 5.5 (`claude-haiku-5-5`, the cheapest Claude model, effort `low`) through the Anthropic SDK's `messages.create`. It uses adaptive thinking and rejects non-default `temperature`, so runs are not exactly repeatable. Haiku 5.5 has no server-side refusal fallback. A `refusal` stop reason returns an empty answer, which abstains as `no_citations`. Token usage goes into the `generate_answer` span metadata. Context chunks are numbered `[1]..[n]`. `CITATION_PATTERN` extracts citations and also normalizes `【1】` and `[1, 2]` styles, then maps them back to chunk metadata.

Constants shared across files that must stay in sync: the collection name `finance_chunks` (in `pipeline.py`, `index_qdrant.py` and `retrieval.py`) and the embedding model name (in `embed.py`, `retrieval.py` and `generation.py`). Changing the embedding model or the chunk header requires `--full` or re-embedding plus `--reindex`.

Embedding/reranker models and the Qdrant client are loaded at module import, so importing `retrieval` or `generation` is slow and needs Qdrant reachable.

## Observability

- `logging_config.setup_logging()` installs a JSON formatter on the root logger. Pass structured fields via `extra={"fields": {...}}`. It must run before other modules log, which is why `api.py` calls it before importing `generation`.
- Every `/ask` request gets a `request_id` (also sent as the `X-Request-ID` header on errors). It is propagated into Langfuse trace metadata, and the response includes the Langfuse `trace_id`.
- Langfuse spans come from `@observe` on the retrieve, generate, citation-extraction and top-level functions. Span metadata records scores, timings and the abstain reason. The FastAPI lifespan flushes the Langfuse client on shutdown.

## Project Purpose and Goals

This is a personal capstone and portfolio project. I'm building it to show employers that I can design, build, evaluate and ship a production-style RAG system, for AI/ML engineering roles. Every decision should be one I can explain and defend in an interview.

The system answers finance questions over Apple and Microsoft 10-Ks and Q4 2025 earnings-call transcripts. Each answer must be grounded in the retrieved text and carry citations. When the evidence is weak, the system must abstain and not guess. Trustworthiness matters more than coverage or fluency.

### What "done" looks like
- Evaluation: a labeled question set (answerable and unanswerable), a scoring script, and a saved baseline. Metrics: retrieval (hit@k, recall@k, MRR), answer correctness, citation support, abstention accuracy, and latency.
- Docker: `docker compose up` starts the API and Qdrant together, with persistent Qdrant storage and secrets supplied through environment variables.
- Documentation and demo: a README with an architecture diagram, setup steps, example requests and responses, evaluation results, and limitations. Plus a short demo showing a cited answer, an abstention, and the `/docs` page.

## Status
Done: ingestion, chunking, embedding, indexing, retrieval with reranking, generation with citations, FastAPI, observability, evaluation (baseline in `eval/results/baseline_report.md`), Docker, README.
Remaining: full eval rerun with Claude Haiku 5.5 on the fixed index (then fill the "Pending" note in the README's Evaluation section and replace the illustrative cited-answer example with real output), and the demo.

## How to work with me
- I'm a beginner at evaluation and Docker. Explain new concepts simply, and teach before you build.
- Plan first, then wait for my approval before making large changes.
- Keep diffs small. Explain why you chose an approach and what the trade-offs are, so I can reuse it in the README and in interviews.
- Don't change retrieval, chunking, prompts or thresholds while building evaluation. The first run must measure the system as it is today, so I have a baseline.
- Never read, print or commit `.env` or any API keys.
- If something is ambiguous, ask me. Don't assume.

## Known issues to investigate through evaluation
- Abstention compares `MIN_SCORE` to the vector score of the top chunk after reranking. Measured: at 0.35 this never changes a decision, because the gate never fires at all (off-topic queries score 0.41-0.58, in-domain 0.64+). On-topic unanswerable questions score like answerable ones, so the LLM refusal is the real answerability gate.
- Metadata extraction depends on the filename pattern and only covers Apple and Microsoft.
