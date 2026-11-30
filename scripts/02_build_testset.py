"""Build the test set.

1. Stratified sample of papers: ceil(frac * n) papers per category (min 1),
   so every one of the 28 categories is represented, not only the big ones.
2. For each sampled paper, a random passage from a random body page
   (reference lists skipped, appendix pages sometimes). Random rather than the
   abstract, so questions are not biased toward the easiest, most-cited text.
3. GPT OSS 120B writes one question + reference answer per passage; question types
   rotate (factual / numeric / conceptual). Multi-hop questions combine two papers
   from the same category.
4. Gemma4 26B (a different model, to avoid the generator grading itself) filters each
   item: answerable from the passage, reference correct, non-trivial; plus a separate check that
   sees ONLY the question text (like a real user's query) and rejects questions that do not name
   which paper/system they are about.
   Rejected items are kept in testset_rejected.json; a rejected paper gets one retry
   on a different passage.
5. Hand-written edge cases (data/manual_questions.json) are appended.

Usage:  python scripts/02_build_testset.py [--seed 42] [--frac 0.25] [--n-multihop 12] [--workers 4]
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.lehmus import FAST_MODEL, JUDGE_MODEL  # noqa: E402
from src.llm_cache import chat_json  # noqa: E402
from src.papers import load_documents, sample_passage  # noqa: E402

DATA = ROOT / "data"

SYSTEM = ("You write evaluation questions for a question-answering system built on a collection of "
          "183 scientific papers about AI engineering (LLMs, agents, RAG, evaluation, safety, applications). "
          "Its users are software developers learning about AI engineering.")

TYPE_INSTR = {
    "factual": "Ask for a specific fact: a method detail, definition, component, dataset or design choice.",
    "numeric": "Ask about a specific number reported in the passage (a result, setting, size or count). "
               "If the passage contains no meaningful number, write a factual question instead and set type to 'factual'.",
    "conceptual": "Ask why or how something works, or what a reported finding implies.",
}

RULES = """Rules:
- The user does not see the passage. The question must be self-contained and unambiguous within the whole
  collection: always include the distinctive name of the system, method, benchmark or paper it is about
  (e.g. "In WOLF, ..." or "In the paper on <topic>, ..."). Never refer to "the study", "the proposed method",
  "the selected model" or similar without such a name.
- Never write "the passage", "the text", "this paper", "the authors" or "the study".
- Paraphrase; do not copy long phrases from the passage.
- The reference answer must be fully supported by the passage, 1-3 sentences, no extra knowledge.
- Do not ask about author names, affiliations, acknowledgements, figure/table numbers or section numbers.
Return only JSON: {"question": "...", "reference_answer": "...", "type": "...", "evidence": "<= 30-word quote from the passage that supports the answer"}"""

MULTI_INSTR = ("Write ONE question that can only be answered by combining information from BOTH passages "
               "(e.g. a comparison, or applying an idea from one to the other). Mention both topics explicitly. "
               "Set type to 'multi_hop'.")

FILTER = """You are a strict reviewer of a RAG evaluation test set. Reject anything doubtful.
Given the source passage(s), a question and a reference answer, judge:
- answerable: the passage(s) fully contain the information needed
- reference_correct: the reference answer is correct and fully supported by the passage(s)
- non_trivial: not answerable from the paper title alone, not a yes/no question
Return only JSON: {"answerable": true/false, "reference_correct": true/false, "non_trivial": true/false, "reason": "<one sentence>"}"""

# Judged WITHOUT the passage, so the reviewer sees only what a real user would type.
SPECIFIC = """A user asks the question below to a search assistant over 183 different scientific papers about AI
(many papers use LLaMA, GPT-4, surveys, user studies, benchmarks, agents...). The assistant cannot see which paper
the question was written from.

Is the question specific enough that it clearly points to ONE particular paper, system, method or benchmark?
Answer false if it relies on unnamed references such as "the study", "the paper", "the authors", "the proposed
method/framework/architecture", "the survey", "the selected model", "the experiment", "the user study", unless a
distinctive name (system, benchmark, method or paper title) also appears in the question.

Examples:
- "What is the parameter size of the LLaMA model that was selected to minimize resource usage?" -> false (which study?)
- "According to the study, which three dimensions were surveyed for students' views of JW?" -> false ("the study"; JW alone is weak)
- "Which programming interface does the Voyager environment use to control the agent's movements?" -> true (Voyager)
- "In the WOLF benchmark, how many players take part in each game?" -> true

Question: {question}
Return only JSON: {{"specific": true/false, "reason": "<one sentence>"}}"""


def stratified_sample(docs, frac, rng):
    by_cat = defaultdict(list)
    for d in docs:
        by_cat[d["category"]].append(d)
    picked = []
    for cat in sorted(by_cat):
        group = by_cat[cat]
        picked += rng.sample(group, max(1, math.ceil(frac * len(group))))
    return picked


def gen_single(doc, qtype, attempt, seed):
    rng = random.Random(f"{seed}-{doc['file_num']}-{attempt}")
    p = sample_passage(doc["file_name"], rng)
    user = (f"Paper: {doc['title']}\nPage {p['page']} passage:\n\"\"\"\n{p['passage']}\n\"\"\"\n\n"
            f"Question type: {qtype}. {TYPE_INSTR[qtype]}\n\n{RULES}")
    out, raw = chat_json(JUDGE_MODEL, [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
                         ns="testset_gen", temperature=0.3)
    return {"sources": [{"file_name": doc["file_name"], "title": doc["title"], "category": doc["category"],
                         "page": p["page"], "passage": p["passage"]}], "gen": out, "gen_raw": raw if out is None else None}


def gen_multi(d1, d2, attempt, seed):
    srcs = []
    for d in (d1, d2):
        rng = random.Random(f"{seed}-mh-{d['file_num']}-{attempt}")
        p = sample_passage(d["file_name"], rng, max_chars=2200)
        srcs.append({"file_name": d["file_name"], "title": d["title"], "category": d["category"],
                     "page": p["page"], "passage": p["passage"]})
    user = "".join(f"Paper {i+1}: {s['title']}\nPage {s['page']} passage:\n\"\"\"\n{s['passage']}\n\"\"\"\n\n"
                   for i, s in enumerate(srcs))
    user += f"{MULTI_INSTR}\n\n{RULES}"
    out, raw = chat_json(JUDGE_MODEL, [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
                         ns="testset_gen", temperature=0.3)
    return {"sources": srcs, "gen": out, "gen_raw": raw if out is None else None}


def check(item):
    g = item["gen"]
    if not g or not g.get("question") or not g.get("reference_answer"):
        item["filter"] = {"keep": False, "reason": "generation failed / unparsable"}
        return item
    passages = "".join(f"Passage {i+1} ({s['title']}, p.{s['page']}):\n\"\"\"\n{s['passage']}\n\"\"\"\n\n"
                       for i, s in enumerate(item["sources"]))
    user = f"{passages}Question: {g['question']}\nReference answer: {g['reference_answer']}\n\n{FILTER}"
    v, _ = chat_json(FAST_MODEL, [{"role": "user", "content": user}], ns="testset_filter")
    v = v or {"reason": "filter output unparsable"}
    sp, _ = chat_json(FAST_MODEL, [{"role": "user", "content": SPECIFIC.format(question=g["question"])}],
                      ns="testset_specific")
    sp = sp or {"reason": "specificity output unparsable"}
    v["specific"] = sp.get("specific")
    if sp.get("specific") is not True:
        v["reason"] = f"not specific: {sp.get('reason')} | {v.get('reason', '')}"
    v["keep"] = all(v.get(k) is True for k in ("specific", "answerable", "reference_correct", "non_trivial"))
    item["filter"] = v
    return item


def _run(pool, fn, args, desc):
    """Run fn over args in the pool; the bar advances as each item finishes; input order is kept."""
    futs = {pool.submit(fn, a): i for i, a in enumerate(args)}
    out = [None] * len(args)
    for f in tqdm(as_completed(futs), total=len(futs), desc=desc, unit="q"):
        out[futs[f]] = f.result()
    return out


def run_with_retry(make, pool, label):
    """make(attempt) -> item. Runs attempt 0; failed items get one retry with a new passage."""
    items = _run(pool, lambda m: check(m(0)), make, f"{label} (pass 1)")
    retry_idx = [i for i, it in enumerate(items) if not it["filter"]["keep"]]
    retried = _run(pool, lambda i: check(make[i](1)), retry_idx, f"{label} (retry)")
    rejected = [items[i] for i in retry_idx]
    for i, it in zip(retry_idx, retried):
        items[i] = it
    rejected += [it for it in retried if not it["filter"]["keep"]]
    tqdm.write(f"{label}: kept {sum(it['filter']['keep'] for it in items)} / {len(items)}"
               f"  (rejected attempts: {len(rejected)})")
    return [it for it in items if it["filter"]["keep"]], rejected


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--frac", type=float, default=0.25, help="share of each category's papers to sample")
    ap.add_argument("--n-multihop", type=int, default=12)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    docs = load_documents()
    sample = stratified_sample(docs, args.frac, rng)
    types = ["factual", "numeric", "conceptual"]
    print(f"Sampled {len(sample)} papers from {len({d['category'] for d in sample})} categories")

    # multi-hop pairs: two sampled papers from the same category, biggest categories first, then cycle
    by_cat = defaultdict(list)
    for d in sample:
        by_cat[d["category"]].append(d)
    cats = sorted([c for c in by_cat if len(by_cat[c]) >= 2], key=lambda c: -len(by_cat[c]))
    pairs, k = [], 0
    while len(pairs) < args.n_multihop and cats:
        c = cats[k % len(cats)]
        j = k // len(cats)
        g = by_cat[c]
        if 2 * j + 1 < len(g):
            pairs.append((g[2 * j], g[2 * j + 1]))
        elif j > 10:
            break
        k += 1

    single_makers = [(lambda a, d=d, t=types[i % 3]: gen_single(d, t, a, args.seed)) for i, d in enumerate(sample)]
    multi_makers = [(lambda a, p=p: gen_multi(p[0], p[1], a, args.seed)) for p in pairs]

    # PDF parsing is not thread-safe in every pymupdf version: warm the text cache serially first
    from src.papers import page_texts
    files = sorted({x["file_name"] for x in sample} | {x["file_name"] for p in pairs for x in p})
    for d in tqdm(files, desc="Reading PDFs", unit="pdf"):
        page_texts(d)

    with ThreadPoolExecutor(args.workers) as pool:
        singles, rej1 = run_with_retry(single_makers, pool, "Single-paper questions")
        multis, rej2 = run_with_retry(multi_makers, pool, "Multi-hop questions")

    testset = []
    for prefix, group in (("S", singles), ("M", multis)):
        for i, it in enumerate(group, 1):
            g = it["gen"]
            testset.append({
                "id": f"{prefix}{i:03d}", "type": g.get("type", "multi_hop" if prefix == "M" else "factual"),
                "question": g["question"].strip(), "reference_answer": g["reference_answer"].strip(),
                "expected_behavior": "answer",
                "source_files": [s["file_name"] for s in it["sources"]],
                "source_pages": [s["page"] for s in it["sources"]],
                "categories": sorted({s["category"] for s in it["sources"]}),
                "evidence": g.get("evidence", ""),
                "reference_contexts": [s["passage"] for s in it["sources"]],
                "origin": "generated (GPT OSS 120B), filtered (Gemma4 26B)",
            })
    for m in json.loads((DATA / "manual_questions.json").read_text()):
        testset.append({**m, "source_pages": [], "categories": [], "evidence": "",
                        "reference_contexts": [], "origin": "hand-written edge case"})

    (DATA / "testset.json").write_text(json.dumps(testset, indent=1, ensure_ascii=False))
    (DATA / "testset_rejected.json").write_text(json.dumps(rej1 + rej2, indent=1, ensure_ascii=False))
    cols = ["id", "type", "question", "reference_answer", "expected_behavior", "source_files", "source_pages", "categories", "origin"]
    with (DATA / "testset.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for t in testset:
            w.writerow({c: "; ".join(map(str, t[c])) if isinstance(t[c], list) else t[c] for c in cols})

    from collections import Counter
    print(f"Kept: {len(singles)} single-paper, {len(multis)} multi-hop, + {len(testset)-len(singles)-len(multis)} manual "
          f"= {len(testset)} questions.  Rejected attempts: {len(rej1)+len(rej2)}")
    print("By type:", dict(Counter(t["type"] for t in testset)))
    print("Categories covered:", len({c for t in testset for c in t["categories"]}), "/ 28")


if __name__ == "__main__":
    main()
