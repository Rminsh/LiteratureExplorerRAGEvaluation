"""Show the internal steps of Ragas FactualCorrectness (claims + NLI verdicts) for some test items.

Uses the same judge and the same Ragas disk cache as 05_ragas_eval.py, so it shows exactly
what produced the stored scores.

Usage:  python scripts/debug_factual_correctness.py S005 S049 [--judge big|fast]
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore", category=DeprecationWarning)

import instructor  # noqa: E402
from openai import AsyncOpenAI  # noqa: E402
from ragas.cache import DiskCacheBackend  # noqa: E402
from ragas.llms import llm_factory  # noqa: E402
from ragas.metrics.collections import FactualCorrectness  # noqa: E402

from src.lehmus import BASE, FAST_MODEL, JUDGE_MODEL, KEY  # noqa: E402

DATA = ROOT / "data"


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ids", nargs="+")
    ap.add_argument("--judge", choices=["big", "fast"], default="big")
    args = ap.parse_args()
    model = JUDGE_MODEL if args.judge == "big" else FAST_MODEL
    client = AsyncOpenAI(base_url=BASE, api_key=KEY, timeout=300)
    llm = llm_factory(model, client=client, mode=instructor.Mode.JSON,
                      cache=DiskCacheBackend(str(DATA / "cache" / f"ragas_{args.judge}")),
                      temperature=0.0, max_tokens=8192)
    fc = FactualCorrectness(llm=llm, mode="f1")
    tests = {t["id"]: t for t in json.loads((DATA / "testset_final.json").read_text())}
    resps = {json.loads(l)["id"]: json.loads(l) for l in (DATA / "responses.jsonl").open()}

    for i in args.ids:
        ans, ref = resps[i]["answer"], tests[i]["reference_answer"]
        print(f"\n===== {i} =====\nREFERENCE: {ref}\nRESPONSE:  {ans}")
        for label, text, other in (("response claims vs reference", ans, ref),
                                   ("reference claims vs response", ref, ans)):
            claims = await fc._decompose_claims(text)
            print(f"\n-- {label}: {len(claims)} claims")
            if claims:
                v = await fc._verify_claims(claims, other)
                print(f"   ({len(v.statements)} verdicts returned)")
                for s in v.statements:
                    print(f"   [{s.verdict}] {s.statement}  -- {getattr(s, 'reason', '')[:120]}")
                if len(v.statements) != len(claims):
                    print("   claims were:", claims)
        print("SCORE:", (await fc.ascore(response=ans, reference=ref)).value)


if __name__ == "__main__":
    asyncio.run(main())
