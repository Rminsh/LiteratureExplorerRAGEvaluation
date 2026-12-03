# LiteratureExplorer evaluation

Black-box evaluation of the **LiteratureExplorer** RAG endpoint (XYZ Inc.) for the AI Engineering course,
Assignment 2. It combines a **Ragas** evaluation of the endpoint's outputs with **system tests**
(latency, error handling, robustness, multi-turn, consistency, coverage of the document collection).

The report is submitted separately (Moodle). Its numbers are produced by `scripts/07_analyze.py`
(and `scripts/08_judge_review.py` for the manual judge check) from the files in `data/`.

## What is where

| Path | Content |
|---|---|
| `scripts/` | The pipeline, numbered in execution order (see below) |
| `src/endpoint_client.py` | Cached, rate-limited client for the endpoint (max. 2 parallel, back-off on 429/502, request budget guard) |
| `src/lehmus.py`, `src/llm_cache.py` | Clients for the judge models; disk cache for test-set generation calls |
| `src/papers.py` | PDF text extraction and passage sampling (skips reference lists) |
| `data/documents.csv` | Document list, cleaned, with the file number of each PDF and the **issues found** (`catalog_issue`) |
| `data/manual_questions.json` | 14 hand-written edge-case questions |
| `data/testset.json` | Generated + filtered questions (before manual review) |
| `data/testset_review.json` | Manual review: which items were dropped and why |
| **`data/testset_final.json` / `.csv`** | **The test set used for the evaluation (79 questions)** |
| `data/testset_rejected.json` | Items rejected by the automatic filters (for transparency) |
| **`data/responses.jsonl`** | **Raw endpoint responses for the test set** (answer, retrieved chunks, sources, latency, tokens) |
| `data/raw/` | **Every** endpoint response received (cache), incl. system tests; `requests_log.jsonl` logs every HTTP request (334 in total) |
| `data/results/ragas_scores_big.jsonl` | Ragas scores per question and metric, judge GPT OSS 120B (incl. judge reasons for the custom metric) |
| `data/results/ragas_scores_fast.jsonl` | Second judge (Gemma4 26B) on a subset of metrics, for judge-agreement analysis |
| `data/results/system_tests.json` | Results of all system tests |
| `data/results/judge_review.md` | Manual check of the judge on 15 selected answers (not a random sample): manual verdict vs. each correctness metric |
| `data/results/summary.json`, `summary.md`, `ragas_by_group.png` | Aggregated results (the numbers used in the report, except the manual judge check) |
| `data/cache/llm/` | Cached prompts and outputs of test-set generation and filtering (also contains a first pilot run with a weaker filter, superseded and not used) |

Not included: `data/papers/` (the 1 GB source PDFs, linked in the assignment), `data/cache/ragas_*/`
(Ragas' own judge cache, re-creatable), `.env` (secrets).

## Setup

Python 3.9+ (tested with Python 3.9 on macOS). Package versions are pinned in `requirements.txt`.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # then fill in the endpoint and Lehmus URLs and API keys
```

The Lehmus judge models are only reachable via the **University of Oulu VPN** (being on the campus network
was not enough in our tests). The endpoint is reachable from anywhere.

Only needed to rebuild the test set (scripts 02 and 03): the source PDFs.

```bash
mkdir -p data/papers && cd data/papers
# download papers.zip from the link in the assignment (not published here) into this folder
unzip -q papers.zip            # creates data/papers/papers/*.pdf
```

## Running the pipeline

Every step caches its results. **Re-running any script with the data in this repository sends no new
requests to the endpoint and no new prompts to the judge**: it reproduces the stored results.
To really re-query the endpoint, delete `data/raw/` (watch the ~1000-request budget: a full run needs ~334).

| Step | Command | Endpoint requests | Needs VPN |
|---|---|---|---|
| 0 | `python scripts/00_probe.py` — inspect the response format of both routes | 2 | no |
| 1 | `python scripts/01_check_lehmus.py` — check that judge and embedding models are reachable | 0 | yes |
| 2 | `python scripts/02_build_testset.py [--seed 42] [--frac 0.25] [--n-multihop 12] [--workers 4]` | 0 | yes |
| 3 | `python scripts/03_finalize_testset.py [--seed 42]` — apply manual review, replace dropped items | 0 | yes |
| 4 | `python scripts/04_collect_responses.py [--testset data/testset_final.json] [--out data/responses.jsonl] [--workers 2]` — query the endpoint once per question | 79 | no |
| 5 | `python scripts/05_ragas_eval.py` — Ragas with GPT OSS 120B (all metrics) | 0 | yes |
| 5b | `python scripts/05_ragas_eval.py --judge fast --metrics faithfulness,answer_accuracy,answer_coverage,context_recall,expected_behavior` — second judge | 0 | yes |
| 6 | `python scripts/06_system_tests.py [--tests errors,robustness,multiturn,consistency,context,coverage]` | ~253 | no |
| 7 | `python scripts/07_analyze.py` — aggregate everything into `data/results/summary.*` | 0 | no |
| 8 | `python scripts/08_judge_review.py` — manual judge check table (`data/results/judge_review.md`) | 0 | no |

Rebuilding the test set (steps 2–3) reproduces `data/testset_final.json` from the cache only with the same
`pymupdf` version (text extraction determines the passages and thus the prompts); otherwise new questions are generated.
The evaluation itself always uses the committed `data/testset_final.json`.

Useful options of `05_ragas_eval.py`: `--limit 3` (smoke test), `--metrics a,b` (subset),
`--workers 4` (concurrent evaluations), `--mode MD_JSON` (if a judge does not support JSON mode).
Failed evaluations are recorded and retried on the next run.

`scripts/debug_factual_correctness.py S005 S049` prints the claims and NLI verdicts behind Ragas
FactualCorrectness for given questions; it was used to diagnose why that metric is unusable here.

## Method in brief

- **Test set (79 questions):** stratified sample of 58 papers (≥1 per category, 25% of each category);
  one question per paper from a *random body passage* (not the abstract; reference lists skipped), rotating
  factual / numeric / conceptual; 12 multi-hop questions across two papers of the same category.
  Generated by GPT OSS 120B; filtered by Gemma4 26B (answerable, reference correct, non-trivial, plus a
  question-only check that the question names its paper/system); then manually reviewed (12 dropped, 7 replaced,
  reasons in `testset_review.json`) **before** the endpoint was queried. Plus 14 hand-written edge cases:
  out-of-scope, not in corpus, false premise, typos, Finnish, duplicated papers, corpus-level questions.
- **Ragas metrics** (`ragas.metrics.collections`, Ragas 0.4.4): Faithfulness, Answer Relevancy,
  Context Precision (with reference), Context Recall, **Answer Accuracy** (main correctness metric),
  Factual Correctness and a claim-recall variant ("answer coverage", reported for comparison), and a custom
  `DiscreteMetric` for the expected behaviour on edge cases. Answer-based metrics are not computed for
  "I don't know" replies; those are analysed separately.
- **Judges:** GPT OSS 120B (main), Gemma4 26B (second judge, agreement analysis); embeddings: Lehmus embedding model.
