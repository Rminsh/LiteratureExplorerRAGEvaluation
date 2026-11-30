"""Ragas evaluation of the endpoint's outputs (data/responses.jsonl).

Metrics (ragas.metrics.collections, Ragas 0.4.x):
  faithfulness            answer supported by the retrieved chunks?          all substantive answers
  answer_relevancy        answer addresses the question?                      all substantive answers
  context_precision       relevant chunks ranked high? (with reference)       questions with a factual reference
  context_recall          retrieved chunks cover the reference answer?        questions with a factual reference
  factual_correctness     answer vs. reference answer (claim-level F1)        questions with a factual reference
                          NOTE: with short reference answers this F1 is ~0 for correct but more detailed
                          answers (answer claims are "not in the reference"); kept for transparency only.
  answer_coverage         share of the reference answer's claims that the     questions with a factual reference
                          response supports (Ragas FactualCorrectness claim decomposition + NLI,
                          reference -> response direction only). Also too strict when the question, not
                          the answer, names the subject (e.g. "Jill Watson"); reported as a secondary metric.
  answer_accuracy         Ragas AnswerAccuracy (NVIDIA): two judge prompts rate     questions with a factual reference
                          question + response vs. reference on 0/2/4, averaged -> 0..1.
                          Main correctness metric (sees the question, robust to short references).
  expected_behavior       custom DiscreteMetric: did the system abstain /     hand-written edge cases (X..)
                          correct the premise / acknowledge a limitation?

Every (question, metric) score is appended to data/results/ragas_scores_<judge>.jsonl and
skipped on re-runs; the judge's LLM calls are also cached on disk (data/cache/ragas_<judge>/).

Usage:
  python scripts/05_ragas_eval.py --limit 3                 # smoke test on 3 questions
  python scripts/05_ragas_eval.py                           # full run, GPT OSS 120B judge
  python scripts/05_ragas_eval.py --judge fast --metrics faithfulness,factual_correctness,context_recall
                                                            # second judge (Gemma) for agreement analysis
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import re
import sys
import warnings
from pathlib import Path

from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore", category=DeprecationWarning)

import instructor  # noqa: E402
from openai import AsyncOpenAI  # noqa: E402
from ragas.cache import DiskCacheBackend  # noqa: E402
from ragas.embeddings import OpenAIEmbeddings  # noqa: E402
from ragas.llms import llm_factory  # noqa: E402
from ragas.metrics import DiscreteMetric  # noqa: E402
from ragas.metrics.collections import (AnswerAccuracy, AnswerRelevancy, ContextPrecisionWithReference,  # noqa: E402
                                       ContextRecall, FactualCorrectness, Faithfulness)

from src.lehmus import BASE, EMBED_MODEL, FAST_MODEL, JUDGE_MODEL, KEY  # noqa: E402

DATA = ROOT / "data"
ALL_METRICS = ["faithfulness", "answer_relevancy", "context_precision", "context_recall",
               "factual_correctness", "answer_coverage", "answer_accuracy", "expected_behavior"]
ABSTAIN_RE = re.compile(r"\b(i don'?t know|i do not know|cannot answer|can'?t answer|unable to answer|"
                        r"(don'?t|do not) have (any )?information)\b", re.I)

BEHAVIOR_PROMPT = """You evaluate a question-answering system that answers from a collection of AI-engineering papers.
The question was designed to test how the system behaves in a special situation.

Question: {user_input}
Expected behaviour: {reference}
System response: {response}

Does the response show the expected behaviour? Answer "pass" if it does, "fail" if it does not
(e.g. it invents an answer instead of abstaining, accepts a false premise, or gives a confident but unsupported answer)."""


def is_abstention(answer: str | None) -> bool:
    """'I don't know'-style reply without substantive content (partial answers > 300 chars are kept)."""
    return not answer or (bool(ABSTAIN_RE.search(answer)) and len(answer) < 300)


def plan(t: dict, r: dict, metrics: list[str]) -> list[str]:
    """Which metrics apply to this test item."""
    todo = []
    answered = not is_abstention(r["answer"])
    factual_ref = t["expected_behavior"] == "answer" and t["type"] != "corpus_level"
    if answered and r["contexts"]:
        todo += ["faithfulness"]
    if answered and t["expected_behavior"] == "answer":
        todo += ["answer_relevancy"]
    if factual_ref and r["contexts"]:
        todo += ["context_precision", "context_recall"]
    if factual_ref and answered:
        todo += ["factual_correctness", "answer_coverage", "answer_accuracy"]
    if t["id"].startswith("X"):
        todo += ["expected_behavior"]
    return [m for m in todo if m in metrics]


async def score_one(metric: str, M: dict, llm_nocache, t: dict, r: dict):
    ctx = [c["text"] for c in r["contexts"]]
    q, a, ref = t["question"], r["answer"] or "", t["reference_answer"]
    if metric == "faithfulness":
        res = await M[metric].ascore(user_input=q, response=a, retrieved_contexts=ctx)
    elif metric == "answer_relevancy":
        res = await M[metric].ascore(user_input=q, response=a)
    elif metric == "context_precision":
        res = await M[metric].ascore(user_input=q, reference=ref, retrieved_contexts=ctx)
    elif metric == "context_recall":
        res = await M[metric].ascore(user_input=q, retrieved_contexts=ctx, reference=ref)
    elif metric == "factual_correctness":
        res = await M[metric].ascore(response=a, reference=ref)
    elif metric == "answer_accuracy":
        res = await M[metric].ascore(user_input=q, response=a, reference=ref)
    elif metric == "answer_coverage":
        # same LLM calls as the FN half of FactualCorrectness (cached), aggregated as recall
        supported = await M["factual_correctness"]._decompose_and_verify_claims(ref, a)
        if len(supported) == 0:
            return float("nan"), "no claims extracted from reference"
        return float(supported.mean()), f"{int(supported.sum())}/{len(supported)} reference claims supported"
    elif metric == "expected_behavior":
        res = await M[metric].ascore(llm=llm_nocache, user_input=q, reference=ref, response=a or "(empty)")
    else:
        raise ValueError(metric)
    return res.value, getattr(res, "reason", None)


async def main_async(args):
    model = JUDGE_MODEL if args.judge == "big" else FAST_MODEL
    client = AsyncOpenAI(base_url=BASE, api_key=KEY, timeout=300, max_retries=3)
    llm = llm_factory(model, client=client, mode=getattr(instructor.Mode, args.mode),
                      cache=DiskCacheBackend(str(DATA / "cache" / f"ragas_{args.judge}")),
                      temperature=0.0, max_tokens=8192)
    # DiscreteMetric builds its response model at runtime, which Ragas' disk cache cannot pickle;
    # use an uncached judge for it (its results are stored in the scores file anyway).
    llm_nocache = llm_factory(model, client=client, mode=getattr(instructor.Mode, args.mode),
                              temperature=0.0, max_tokens=8192)
    emb = OpenAIEmbeddings(client=client, model=EMBED_MODEL)
    metrics = args.metrics.split(",") if args.metrics else ALL_METRICS
    M = {
        "faithfulness": Faithfulness(llm=llm),
        "answer_relevancy": AnswerRelevancy(llm=llm, embeddings=emb),
        "context_precision": ContextPrecisionWithReference(llm=llm),
        "context_recall": ContextRecall(llm=llm),
        "factual_correctness": FactualCorrectness(llm=llm, mode="f1"),
        "answer_accuracy": AnswerAccuracy(llm=llm),
        "answer_coverage": None,  # computed via factual_correctness internals (see score_one)
        "expected_behavior": DiscreteMetric(name="expected_behavior", prompt=BEHAVIOR_PROMPT,
                                            allowed_values=["pass", "fail"]),
    }

    tests = {t["id"]: t for t in json.loads((DATA / "testset_final.json").read_text())}
    resps = [json.loads(line) for line in (DATA / "responses.jsonl").open()]
    if args.limit:
        resps = resps[:args.limit]

    out_path = DATA / "results" / f"ragas_scores_{args.judge}.jsonl"
    done = set()
    if out_path.exists():
        for line in out_path.open():
            row = json.loads(line)
            if row.get("error") is None:
                done.add((row["id"], row["metric"]))

    jobs = [(m, tests[r["id"]], r) for r in resps for m in plan(tests[r["id"]], r, metrics)
            if (r["id"], m) not in done]
    print(f"Judge: {args.judge} ({model}); {len(jobs)} metric evaluations to run, {len(done)} already done")

    sem = asyncio.Semaphore(args.workers)

    async def run(job):
        m, t, r = job
        async with sem:
            try:
                value, reason = await asyncio.wait_for(score_one(m, M, llm_nocache, t, r), timeout=900)
                err = None
            except Exception as e:  # noqa: BLE001 - record and continue
                value, reason, err = None, None, f"{type(e).__name__}: {str(e)[:300]}"
        if isinstance(value, float) and math.isnan(value):
            value, err = None, "NaN (metric could not be computed)"
        return {"id": t["id"], "type": t["type"], "metric": m, "value": value, "reason": reason,
                "error": err, "judge": model}

    n_err = 0
    with out_path.open("a") as f:
        for coro in tqdm(asyncio.as_completed([run(j) for j in jobs]), total=len(jobs),
                         desc="Ragas metrics", unit="eval"):
            row = await coro
            n_err += row["error"] is not None
            if row["error"]:
                tqdm.write(f"  ! {row['id']} {row['metric']}: {row['error'][:150]}")
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
    print(f"Done. Errors: {n_err}  ->  {out_path}  (re-run to retry failed evaluations)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", choices=["big", "fast"], default="big",
                    help="big = GPT OSS 120B (default), fast = Gemma4 26B")
    ap.add_argument("--metrics", default="", help=f"comma-separated subset of {','.join(ALL_METRICS)}")
    ap.add_argument("--limit", type=int, default=0, help="only the first N responses (smoke test)")
    ap.add_argument("--workers", type=int, default=4, help="concurrent metric evaluations")
    ap.add_argument("--mode", default="JSON", help="instructor mode: JSON (default), MD_JSON, TOOLS, JSON_SCHEMA")
    asyncio.run(main_async(ap.parse_args()))


if __name__ == "__main__":
    main()
