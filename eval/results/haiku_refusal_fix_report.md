# Evaluation report: `haiku_refusal_fix`

- Run at: 2026-12-04T16:49:47+00:00 (commit `4630bd6`)
- LLM: `claude-haiku-5-5`, embeddings: `BAAI/bge-small-en-v1.5`, top_k=10, candidates=30, MIN_SCORE=0.35

Questions scored: 40

## Headline metrics

| Metric | Value |
|---|---|
| Answer correctness (all questions) | 87.5% |
| Abstention accuracy | 89.2% |
| False abstain rate (answerable, abstained) | 13.8% |
| False answer rate (unanswerable, answered) | 0.0% |
| Citation support (answered, n=28) | 89.3% |
| Key-fact coverage when answered | 96.4% |

## Retrieval

| Subset | n | hit@1 | hit@3 | hit@5 | hit@10 | hit@candidates | recall@5 | recall@10 | MRR |
|---|---|---|---|---|---|---|---|---|---|
| All questions with evidence | 32 | 43.8% | 84.4% | 90.6% | 93.8% | 100.0% | 85.9% | 89.1% | 0.637 |
| Evidence present in index | 32 | 43.8% | 84.4% | 90.6% | 93.8% | 100.0% | 85.9% | 89.1% | 0.637 |

Ingestion gap (evidence not in any indexed chunk): none

## By category

| Category | n | Answer correct | Abstain rate | hit@5 |
|---|---|---|---|---|
| answerable_table | 12 | 83.3% | 8.3% | 91.7% |
| answerable_narrative | 10 | 100.0% | 0.0% | 90.0% |
| cross_company | 4 | 50.0% | 50.0% | 75.0% |
| partial | 3 | 66.7% | 33.3% | 100.0% |
| unanswerable | 8 | 100.0% | 100.0% | n/a |
| ambiguous | 3 | 100.0% | 0.0% | 100.0% |

## Latency (ms)

| Stage | mean | p50 | p95 |
|---|---|---|---|
| total_ms | 2031.9 | 1575.3 | 4628.0 |
| retrieval_ms | 699.5 | 711.5 | 775.5 |
| generation_ms | 1331.0 | 838.4 | 3910.1 |

## Abstention gate analysis

Abstain reasons: {'model_refused': 12}

The gate compares MIN_SCORE=0.35 with the vector score of the rerank-top chunk. Questions where using the max vector score instead would change the gate decision: none.

## Per question

| id | category | abstained (reason) | correct | facts | citations ok | first rank | gate score | max score |
|---|---|---|---|---|---|---|---|---|
| q001 | answerable_table | no | yes | 1.00 | yes | 2 | 0.795 | 0.844 |
| q002 | answerable_table | no | yes | 1.00 | yes | 1 | 0.830 | 0.830 |
| q003 | answerable_table | no | no | 0.00 | no | - | 0.762 | 0.778 |
| q004 | answerable_table | no | yes | 1.00 | yes | 1 | 0.801 | 0.802 |
| q005 | answerable_table | no | yes | 1.00 | yes | 2 | 0.776 | 0.783 |
| q006 | answerable_table | no | yes | 1.00 | yes | 1 | 0.791 | 0.820 |
| q007 | answerable_table | no | yes | 1.00 | yes | 3 | 0.779 | 0.879 |
| q008 | answerable_table | no | yes | 1.00 | yes | 2 | 0.780 | 0.864 |
| q009 | answerable_table | no | yes | 1.00 | yes | 3 | 0.776 | 0.804 |
| q010 | answerable_table | yes (model_refused) | no | 0.00 | - | 2 | 0.771 | 0.828 |
| q011 | answerable_table | no | yes | 1.00 | yes | 1 | 0.832 | 0.832 |
| q012 | answerable_table | no | yes | 1.00 | yes | 2 | 0.788 | 0.788 |
| q013 | answerable_narrative | no | yes | 1.00 | yes | 1 | 0.783 | 0.783 |
| q014 | answerable_narrative | no | yes | 1.00 | yes | 1 | 0.738 | 0.852 |
| q015 | answerable_narrative | no | yes | 1.00 | yes | 1 | 0.771 | 0.810 |
| q016 | answerable_narrative | no | yes | 1.00 | yes | 4 | 0.683 | 0.732 |
| q017 | answerable_narrative | no | yes | 1.00 | yes | 1 | 0.795 | 0.833 |
| q018 | answerable_narrative | no | yes | 1.00 | yes | 2 | 0.694 | 0.767 |
| q019 | answerable_narrative | no | yes | 1.00 | yes | 1 | 0.739 | 0.739 |
| q020 | answerable_narrative | no | yes | 1.00 | yes | 1 | 0.829 | 0.829 |
| q021 | answerable_narrative | no | yes | 1.00 | yes | 9 | 0.727 | 0.769 |
| q022 | answerable_narrative | no | yes | 1.00 | yes | 1 | 0.747 | 0.800 |
| q023 | cross_company | yes (model_refused) | no | 0.00 | - | 2 | 0.686 | 0.727 |
| q024 | cross_company | no | yes | 1.00 | yes | 1 | 0.801 | 0.801 |
| q025 | cross_company | yes (model_refused) | no | 0.00 | - | - | 0.704 | 0.727 |
| q026 | cross_company | no | yes | 1.00 | no | 2 | 0.791 | 0.817 |
| q027 | unanswerable | yes (model_refused) | yes | - | - | - | 0.689 | 0.758 |
| q028 | unanswerable | yes (model_refused) | yes | - | - | - | 0.694 | 0.739 |
| q029 | unanswerable | yes (model_refused) | yes | - | - | - | 0.759 | 0.784 |
| q030 | unanswerable | yes (model_refused) | yes | - | - | - | 0.658 | 0.691 |
| q031 | unanswerable | yes (model_refused) | yes | - | - | - | 0.657 | 0.688 |
| q032 | unanswerable | yes (model_refused) | yes | - | - | - | 0.728 | 0.786 |
| q033 | unanswerable | yes (model_refused) | yes | - | - | - | 0.768 | 0.840 |
| q034 | unanswerable | yes (model_refused) | yes | - | - | - | 0.694 | 0.786 |
| q035 | partial | no | yes | 1.00 | yes | 3 | 0.743 | 0.813 |
| q036 | partial | no | yes | 1.00 | yes | 5 | 0.759 | 0.784 |
| q037 | partial | yes (model_refused) | no | 0.00 | - | 1 | 0.747 | 0.747 |
| q038 | ambiguous | no | yes | 1.00 | no | 3 | 0.732 | 0.754 |
| q039 | ambiguous | no | yes | 1.00 | yes | 1 | 0.638 | 0.687 |
| q040 | ambiguous | no | yes | 1.00 | yes | 2 | 0.695 | 0.746 |
