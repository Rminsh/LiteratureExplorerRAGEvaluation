"""Send every test-set question to the endpoint once and store the raw responses.

One request per question to POST /v1/chat/completions: the response already contains the
generated answer AND the retrieved chunks ("contexts"), which is what Ragas needs.
Requests are cached (src/endpoint_client.py), so re-running costs no endpoint requests.

Output: data/responses.jsonl (one line per question: answer, contexts, sources, latency, status, usage)

Usage:  python scripts/04_collect_responses.py [--testset data/testset_final.json] [--workers 2]
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.endpoint_client import chat, requests_used  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--testset", default=str(ROOT / "data" / "testset_final.json"))
    ap.add_argument("--out", default=str(ROOT / "data" / "responses.jsonl"))
    ap.add_argument("--workers", type=int, default=2, help="parallel requests (assignment allows 2-3)")
    args = ap.parse_args()

    testset = json.loads(Path(args.testset).read_text())
    before = requests_used()
    results = [None] * len(testset)
    with ThreadPoolExecutor(min(args.workers, 3)) as pool:
        futs = {pool.submit(chat, t["question"], tag=f"testset:{t['id']}"): i for i, t in enumerate(testset)}
        for f in tqdm(as_completed(futs), total=len(futs), desc="Querying endpoint", unit="q"):
            results[futs[f]] = f.result()

    n_err = 0
    with open(args.out, "w") as out:
        for t, rec in zip(testset, results):
            resp = rec["response"] or {}
            choices = resp.get("choices") or [{}]
            ok = rec["status"] == 200 and bool(choices[0].get("message"))
            n_err += not ok
            out.write(json.dumps({
                "id": t["id"], "type": t["type"], "question": t["question"],
                "status": rec["status"], "latency_s": rec["latency_s"],
                "answer": (choices[0].get("message") or {}).get("content") if ok else None,
                "finish_reason": choices[0].get("finish_reason"),
                "contexts": resp.get("contexts", []), "sources": resp.get("sources", []),
                "usage": resp.get("usage"), "error": rec.get("error") or (None if ok else rec.get("response_text")),
                "timestamp": rec["timestamp"],
            }, ensure_ascii=False) + "\n")

    print(f"Wrote {len(testset)} responses to {args.out}  (errors: {n_err})")
    print(f"Endpoint requests: {requests_used() - before} new, {requests_used()} total so far")


if __name__ == "__main__":
    main()
