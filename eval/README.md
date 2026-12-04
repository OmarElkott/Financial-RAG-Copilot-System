# Evaluation

Measures the RAG system on a fixed, labeled question set, so every change can be compared
with a saved baseline instead of being judged by eye.

## Files

| File | What it is |
|---|---|
| `questions.jsonl` | 40 labeled questions in 6 categories: `answerable_table`, `answerable_narrative`, `cross_company`, `partial`, `ambiguous`, `unanswerable` |
| `run_eval.py` | Runs every question through the real system and saves the raw outputs (costs LLM calls) |
| `score.py` | Computes the metrics from a saved run (free, takes seconds, can be rerun at any time) |
| `retrieval_eval.py` | Retrieval metrics only (hit@k, recall@k, MRR, ingestion gap). No LLM calls, so it is free: use it to iterate on ingestion and retrieval, then confirm with one full run |
| `results/<name>.chunks.jsonl` | Snapshot of the chunk texts the run used. Chunk IDs are positional, so after re-chunking the same ID points at different text; `score.py` reads the snapshot so old runs stay re-scorable |
| `results/baseline_report.md` | The first run, which measures the system as it was before any tuning. Its raw `baseline.jsonl` was later overwritten by an interrupted re-run (kept as `partial_rerun_0904.jsonl`), so the report is the record of that run. `run_eval.py` now refuses to overwrite an existing run name |

`run_eval.py` waits 30 seconds between questions (`--delay`). Groq's free tier allows 8,000
tokens per minute, and one question uses about 4,000. Without the pause, the client sits in
429 retries, the measured "generation latency" turns into rate-limit waiting, and some
questions fail. This also means the hosted free tier serves about 2 questions per minute,
which is worth stating when you discuss production readiness.

Groq's free tier also caps usage at 200,000 tokens per day, and a full run uses about
160,000, so plan on **one full run per day**. That is why `retrieval_eval.py` exists.

Running and scoring are separate steps, so you can change a metric and rescore without
calling the LLM again.

## How to run

```bash
docker start qdrant                                  # Qdrant must be up; .env must hold GROQ_API_KEY
.venv/bin/python eval/run_eval.py --name my_change   # ~40 LLM calls, ~22 min
.venv/bin/python eval/score.py --name my_change      # writes my_change_report.md and my_change_summary.json
```

Then compare `results/my_change_report.md` with `results/baseline_report.md`.

## Labels

Each question has:
- `evidence_quotes`: groups of short verbatim snippets from the source document. Each group is
  one piece of evidence the answer needs, such as Apple's figure and Microsoft's figure. Any
  alternative inside a group is enough. A retrieved chunk is **relevant** if it contains one of
  them (matching ignores spacing and punctuation), or the quote's exact reported figure, such
  as `416,161`. The second rule exists because a 10-K repeats the same number in several
  tables (MD&A, income statement, notes), while the label lists only one of them. Without it,
  a correct citation to the income statement would count as a miss.
- `key_facts`: groups of strings the answer must contain, such as `["416,161", "416.2 billion"]`.
  An answer is **correct** only if every group is matched.

Expected behaviour by category:
- answerable, cross-company or partial: the system should **answer**.
- unanswerable: it should **abstain**.
- ambiguous: either outcome is acceptable, either abstaining or giving both companies' figures.

## Metrics

| Metric | Meaning |
|---|---|
| **hit@k** | Share of questions where at least one relevant chunk is in the top k results |
| **recall@k** | Share of the needed evidence groups found in the top k. This is lower than hit@k on cross-company questions, which need two pieces |
| **hit@candidates** | The same check over all 30 vector-search candidates, before reranking. If hit@candidates is high but hit@5 is low, the reranker is the problem. If hit@candidates is low, vector search (or ingestion) is the problem |
| **MRR** | Mean of 1 / (rank of the first relevant chunk). 1.0 means the evidence was always ranked first |
| **Answer correctness** | Answered and contains every key fact. For unanswerable questions, abstaining counts as correct |
| **Citation support** | For answered questions, whether the chunks the answer *cites* contain the labeled evidence. This catches correct-looking answers with wrong citations |
| **Abstention accuracy** | Share of questions where answering or abstaining matched the label. It is broken into the **false abstain rate** (abstained on an answerable question, a coverage cost) and the **false answer rate** (answered an unanswerable question, a trust cost) |
| **Latency** | Mean, p50 and p95 of total, retrieval and generation time |

The report also lists:
- **Ingestion gap:** questions whose evidence appears in *no* indexed chunk. These questions
  can't be answered by any retrieval setting, so retrieval metrics are shown with and without
  them.
- **Gate analysis:** the known issue that `MIN_SCORE` is checked against the vector score of
  the *rerank-top* chunk. The report lists the questions where using the highest vector score
  instead would change the decision.

## Limitations (good to mention in interviews)

- Scoring uses string matching, not an LLM judge. That makes it deterministic, free and easy to
  explain, but a correct paraphrase without a labeled key fact counts as wrong. Read the
  per-question table before trusting a single number.
- 40 questions is small, so one question is worth 2.5 percentage points. Treat small changes
  as noise.
- The LLM runs at temperature 0, but hosted models are not perfectly deterministic. Runs can
  differ slightly.
- Evidence labels point to the 10-K. An answer that is correct and cited from the earnings
  call instead counts as correct, but its citation support counts as "no".
- Partial questions are scored only on the answerable half. The scorer does not check whether
  the answer says the other half is missing.
