# Evaluation report: `baseline`

- Run at: 2026-12-03T13:49:45+00:00 (commit `8655a24`)
- LLM: `openai/gpt-oss-20b`, embeddings: `BAAI/bge-small-en-v1.5`, top_k=10, candidates=30, MIN_SCORE=0.35

Questions scored: 38 (errors, not scored: q030, q032)

## Headline metrics

| Metric | Value |
|---|---|
| Answer correctness (all questions) | 71.1% |
| Abstention accuracy | 85.7% |
| False abstain rate (answerable, abstained) | 17.2% |
| False answer rate (unanswerable, answered) | 0.0% |
| Citation support (answered, n=27) | 77.8% |
| Key-fact coverage when answered | 81.5% |

## Retrieval

| Subset | n | hit@1 | hit@3 | hit@5 | hit@10 | hit@candidates | recall@5 | recall@10 | MRR |
|---|---|---|---|---|---|---|---|---|---|
| All questions with evidence | 32 | 40.6% | 68.8% | 75.0% | 78.1% | 81.2% | 70.3% | 75.0% | 0.544 |
| Evidence present in index | 24 | 50.0% | 87.5% | 95.8% | 100.0% | 100.0% | 91.7% | 97.9% | 0.684 |

Ingestion gap (evidence not in any indexed chunk): q013, q014, q015, q016, q017, q018, q025, q039

## By category

| Category | n | Answer correct | Abstain rate | hit@5 |
|---|---|---|---|---|
| answerable_table | 12 | 91.7% | 8.3% | 100.0% |
| answerable_narrative | 10 | 40.0% | 30.0% | 30.0% |
| cross_company | 4 | 75.0% | 25.0% | 75.0% |
| partial | 3 | 100.0% | 0.0% | 100.0% |
| unanswerable | 6 | 100.0% | 100.0% | n/a |
| ambiguous | 3 | 0.0% | 0.0% | 100.0% |

## Latency (ms)

| Stage | mean | p50 | p95 |
|---|---|---|---|
| total_ms | 21122.6 | 22993.4 | 29062.3 |
| retrieval_ms | 687.4 | 690.2 | 735.2 |
| generation_ms | 20434.3 | 22349.0 | 28371.4 |

## Abstention gate analysis

Abstain reasons: {'model_refused': 11}

The gate compares MIN_SCORE=0.35 with the vector score of the rerank-top chunk. Questions where using the max vector score instead would change the gate decision: none.

## Per question

| id | category | abstained (reason) | correct | facts | citations ok | first rank | gate score | max score |
|---|---|---|---|---|---|---|---|---|
| q001 | answerable_table | no | yes | 1.00 | yes | 3 | 0.814 | 0.836 |
| q002 | answerable_table | no | yes | 1.00 | yes | 3 | 0.718 | 0.779 |
| q003 | answerable_table | no | yes | 1.00 | yes | 4 | 0.762 | 0.787 |
| q004 | answerable_table | no | yes | 1.00 | yes | 1 | 0.775 | 0.825 |
| q005 | answerable_table | no | yes | 1.00 | yes | 1 | 0.779 | 0.779 |
| q006 | answerable_table | no | yes | 1.00 | yes | 1 | 0.796 | 0.831 |
| q007 | answerable_table | no | yes | 1.00 | yes | 3 | 0.779 | 0.879 |
| q008 | answerable_table | no | yes | 1.00 | yes | 2 | 0.780 | 0.864 |
| q009 | answerable_table | no | yes | 1.00 | yes | 2 | 0.807 | 0.807 |
| q010 | answerable_table | yes (model_refused) | no | 0.00 | - | 1 | 0.784 | 0.828 |
| q011 | answerable_table | no | yes | 1.00 | yes | 1 | 0.832 | 0.832 |
| q012 | answerable_table | no | yes | 1.00 | yes | 2 | 0.788 | 0.788 |
| q013 | answerable_narrative | yes (model_refused) | no | 0.00 | - | - | 0.721 | 0.739 |
| q014 | answerable_narrative | no | no | 0.00 | no | - | 0.792 | 0.802 |
| q015 | answerable_narrative | no | no | 0.00 | no | - | 0.725 | 0.802 |
| q016 | answerable_narrative | yes (model_refused) | no | 0.00 | - | - | 0.623 | 0.677 |
| q017 | answerable_narrative | no | no | 0.00 | no | - | 0.767 | 0.768 |
| q018 | answerable_narrative | yes (model_refused) | no | 0.00 | - | - | 0.601 | 0.634 |
| q019 | answerable_narrative | no | yes | 1.00 | yes | 1 | 0.739 | 0.739 |
| q020 | answerable_narrative | no | yes | 1.00 | yes | 1 | 0.829 | 0.829 |
| q021 | answerable_narrative | no | yes | 1.00 | yes | 8 | 0.674 | 0.769 |
| q022 | answerable_narrative | no | yes | 1.00 | yes | 1 | 0.747 | 0.800 |
| q023 | cross_company | no | yes | 1.00 | yes | 1 | 0.674 | 0.727 |
| q024 | cross_company | no | yes | 1.00 | yes | 1 | 0.801 | 0.801 |
| q025 | cross_company | yes (model_refused) | no | 0.00 | - | - | 0.704 | 0.727 |
| q026 | cross_company | no | yes | 1.00 | yes | 3 | 0.791 | 0.817 |
| q027 | unanswerable | yes (model_refused) | yes | - | - | - | 0.689 | 0.747 |
| q028 | unanswerable | yes (model_refused) | yes | - | - | - | 0.679 | 0.741 |
| q029 | unanswerable | yes (model_refused) | yes | - | - | - | 0.759 | 0.784 |
| q031 | unanswerable | yes (model_refused) | yes | - | - | - | 0.657 | 0.688 |
| q033 | unanswerable | yes (model_refused) | yes | - | - | - | 0.768 | 0.840 |
| q034 | unanswerable | yes (model_refused) | yes | - | - | - | 0.675 | 0.786 |
| q035 | partial | no | yes | 1.00 | yes | 1 | 0.787 | 0.787 |
| q036 | partial | no | yes | 1.00 | yes | 5 | 0.784 | 0.784 |
| q037 | partial | no | yes | 1.00 | yes | 1 | 0.747 | 0.747 |
| q038 | ambiguous | no | no | 0.50 | no | 2 | 0.732 | 0.754 |
| q039 | ambiguous | no | no | 0.50 | no | 1 | 0.687 | 0.687 |
| q040 | ambiguous | no | no | 0.00 | no | 2 | 0.695 | 0.746 |
