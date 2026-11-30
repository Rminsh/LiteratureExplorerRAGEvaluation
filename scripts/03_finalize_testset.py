"""Apply the manual review (data/testset_review.json) to data/testset.json.

- Drops the reviewed items.
- For each dropped single-paper item, generates a replacement question from the SAME paper
  (new random passage, same question type), skipping passages that look like reference lists,
  and runs it through the same filters as scripts/02_build_testset.py.
- Replacements that a later manual review rejects can be listed in "rejected_replacements"
  ({question text: reason}); the script then tries the next passage.

Writes data/testset_final.json and data/testset_final.csv (the test set used for the evaluation).

Usage:  python scripts/03_finalize_testset.py [--seed 42]
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import sys
from pathlib import Path

from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.papers import load_documents, ref_density  # noqa: E402

spec = importlib.util.spec_from_file_location("build", ROOT / "scripts" / "02_build_testset.py")
build = importlib.util.module_from_spec(spec)
spec.loader.exec_module(build)

DATA = ROOT / "data"
MAX_ATTEMPTS = 8


def replacement(doc, qtype, seed, rejected, bar):
    for attempt in range(2, 2 + MAX_ATTEMPTS):  # attempts 0/1 were used by 02_build_testset.py
        bar.set_postfix_str(f"{doc['file_name'][:30]}, attempt {attempt}")
        item = build.gen_single(doc, qtype, attempt, seed)
        if ref_density(item["sources"][0]["passage"]) >= 3:
            continue
        item = build.check(item)
        q = (item["gen"] or {}).get("question", "").strip()
        if item["filter"]["keep"] and q not in rejected:
            return item, attempt
    return None, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    testset = json.loads((DATA / "testset.json").read_text())
    review = json.loads((DATA / "testset_review.json").read_text())
    dropped, rejected = review["dropped"], review.get("rejected_replacements", {})
    docs = {d["file_name"]: d for d in load_documents()}

    final = []
    n_replace = sum(1 for t in testset if t["id"] in dropped and t["id"].startswith("S"))
    bar = tqdm(total=n_replace, desc="Replacing dropped questions", unit="q")
    for t in testset:
        if t["id"] not in dropped:
            final.append(t)
            continue
        if not t["id"].startswith("S"):
            tqdm.write(f"{t['id']}: dropped (not replaced)")
            continue
        doc = docs[t["source_files"][0]]
        item, attempt = replacement(doc, t["type"] if t["type"] in build.TYPE_INSTR else "factual",
                                    args.seed, rejected, bar)
        bar.update(1)
        if item is None:
            tqdm.write(f"{t['id']}: dropped, no valid replacement found for {doc['file_name']}")
            continue
        g, s = item["gen"], item["sources"][0]
        new = {**t, "id": t["id"] + "r", "type": g.get("type", t["type"]), "question": g["question"].strip(),
               "reference_answer": g["reference_answer"].strip(), "source_pages": [s["page"]],
               "evidence": g.get("evidence", ""), "reference_contexts": [s["passage"]],
               "origin": t["origin"] + f"; replacement after manual review (attempt {attempt})"}
        final.append(new)
        tqdm.write(f"{t['id']} -> {new['id']} [{new['type']}] {new['question']}\n      -> {new['reference_answer'][:200]}")

    bar.close()
    (DATA / "testset_final.json").write_text(json.dumps(final, indent=1, ensure_ascii=False))
    cols = ["id", "type", "question", "reference_answer", "expected_behavior", "source_files", "source_pages",
            "categories", "origin"]
    with (DATA / "testset_final.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for t in final:
            w.writerow({c: "; ".join(map(str, t[c])) if isinstance(t[c], list) else t[c] for c in cols})
    from collections import Counter
    print(f"\nFinal test set: {len(final)} questions, "
          f"{len({c for t in final for c in t['categories']})} / 28 categories")
    print("By type:", dict(Counter(t["type"] for t in final)))


if __name__ == "__main__":
    main()
