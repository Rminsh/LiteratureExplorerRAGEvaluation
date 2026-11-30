"""Aggregate all results into data/results/summary.json and data/results/summary.md (+ a figure).

Reads only local files (no endpoint or judge calls):
  data/testset_final.json, data/responses.jsonl, data/results/ragas_scores_{big,fast}.jsonl,
  data/results/system_tests.json, data/raw/** (all cached endpoint responses), data/documents.csv

Usage:  python scripts/07_analyze.py
"""
from __future__ import annotations

import csv
import glob
import json
import random
import re
import statistics as st
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.papers import ref_density  # noqa: E402

DATA, RES = ROOT / "data", ROOT / "data" / "results"
ABSTAIN = re.compile(r"\b(i don'?t know|i do not know|cannot answer|can'?t answer|unable to answer|"
                     r"(don'?t|do not) have (any )?information)\b", re.I)
ANSWER_METRICS = {"faithfulness", "answer_relevancy", "factual_correctness", "answer_coverage", "answer_accuracy"}
DUP_TWINS = {17: 37, 37: 17, 28: 39, 39: 28, 43: 58, 58: 43}


def is_abstention(a):
    return not a or (bool(ABSTAIN.search(a)) and len(a) < 300)


def doc_num(source: str):
    return int(source.split(" - ")[0]) if source[:3].isdigit() else None


def pct(x, n):
    return f"{x}/{n} ({100 * x / n:.0f}%)" if n else "-"


def boot_ci(v, n=2000, seed=0):
    if len(v) < 2:
        return [None, None]
    rng = random.Random(seed)
    means = sorted(st.mean(rng.choices(v, k=len(v))) for _ in range(n))
    return [round(means[int(0.025 * n)], 2), round(means[int(0.975 * n)], 2)]


def load_scores(judge, resp):
    path = RES / f"ragas_scores_{judge}.jsonl"
    rows = {}
    if not path.exists():
        return rows
    for line in path.open():
        r = json.loads(line)
        k = (r["id"], r["metric"])
        if r["error"] is None or k not in rows:
            rows[k] = r
    # answer-based metrics are not defined for abstentions (re-applied with the final abstention rule)
    return {k: r for k, r in rows.items() if not (k[1] in ANSWER_METRICS and is_abstention(resp[k[0]]["answer"]))}


def group(t):
    return "multi_hop" if t["type"] == "multi_hop" else ("edge_case" if t["id"].startswith("X") else "single_paper")


def main():
    tests = {t["id"]: t for t in json.loads((DATA / "testset_final.json").read_text())}
    resp = {json.loads(l)["id"]: json.loads(l) for l in (DATA / "responses.jsonl").open()}
    docs = list(csv.DictReader((DATA / "documents.csv").open()))
    sysr = json.loads((RES / "system_tests.json").read_text()) if (RES / "system_tests.json").exists() else {}
    big, fast = load_scores("big", resp), load_scores("fast", resp)
    S = {}

    # ---- test set
    S["testset"] = {"n": len(tests), "by_type": Counter(t["type"] for t in tests.values()),
                    "by_group": Counter(group(t) for t in tests.values()),
                    "papers": len({f for t in tests.values() for f in t["source_files"]}),
                    "categories": len({c for t in tests.values() for c in t["categories"]})}

    # ---- requests & latency
    log = [json.loads(l) for l in (DATA / "raw" / "requests_log.jsonl").open()]
    S["endpoint_requests_total"] = len(log)
    lat = sorted(r["latency_s"] for r in resp.values())
    ctx_lat = sorted(r["latency_s"] for r in sysr.get("context", []))
    S["latency"] = {
        "chat_2_parallel": {"n": len(lat), "median": round(st.median(lat), 2),
                            "p95": round(lat[int(0.95 * len(lat)) - 1], 2), "max": lat[-1]},
        "context_sequential": {"n": len(ctx_lat), "median": round(st.median(ctx_lat), 2) if ctx_lat else None,
                               "max": ctx_lat[-1] if ctx_lat else None},
        "chat_latency_answered_vs_abstained": {
            "answered_median": round(st.median([r["latency_s"] for r in resp.values() if not is_abstention(r["answer"])]), 2),
            "abstained_median": round(st.median([r["latency_s"] for r in resp.values() if is_abstention(r["answer"])]), 2)},
        "prompt_tokens_median": st.median(r["usage"]["prompt_tokens"] for r in resp.values() if r.get("usage")),
        "completion_tokens_median": st.median(r["usage"]["completion_tokens"] for r in resp.values() if r.get("usage")),
    }

    # ---- Ragas (main judge) per metric and group
    metrics = ["faithfulness", "answer_relevancy", "context_precision", "context_recall",
               "answer_accuracy", "answer_coverage", "factual_correctness"]
    S["ragas_big"] = {}
    for m in metrics:
        vals = [(i, r["value"]) for (i, mm), r in big.items() if mm == m and r["value"] is not None]
        v = [x for _, x in vals]
        by_g, by_t = defaultdict(list), defaultdict(list)
        for i, x in vals:
            by_g[group(tests[i])].append(x)
            by_t[tests[i]["type"]].append(x)
        S["ragas_big"][m] = {"n": len(v), "mean": round(st.mean(v), 2), "median": round(st.median(v), 2),
                             "ci95": boot_ci(v), "share_below_0.5": round(sum(x < 0.5 for x in v) / len(v), 2),
                             "by_group": {g: {"n": len(x), "mean": round(st.mean(x), 2)} for g, x in by_g.items()},
                             "by_type": {g: {"n": len(x), "mean": round(st.mean(x), 2)} for g, x in by_t.items()}}
    # factual correctness artefact
    fc0_cov1 = [i for (i, m), r in big.items() if m == "factual_correctness" and r["value"] == 0
                and (big.get((i, "answer_coverage")) or {}).get("value") == 1.0]
    S["factual_correctness_artefact"] = {"fc_f1_zero_but_full_coverage": len(fc0_cov1), "ids": sorted(fc0_cov1)}
    S["low_faithfulness"] = sorted([(i, r["value"]) for (i, m), r in big.items()
                                    if m == "faithfulness" and r["value"] is not None and r["value"] < 0.7], key=lambda x: x[1])

    # ---- answerable questions end-to-end
    answerable = [t for t in tests.values() if t["expected_behavior"] == "answer" and t["type"] != "corpus_level"]
    missing_docs = {int(d["file_num"]) for d in docs if "missing from the index" in d["catalog_issue"]}
    outcome = Counter()
    abst_rows = []
    for t in answerable:
        r = resp[t["id"]]
        if is_abstention(r["answer"]):
            gold = {int(f[:3]) for f in t["source_files"]}
            got = {doc_num(s) for s in r["sources"]}
            recall = (big.get((t["id"], "context_recall")) or {}).get("value")
            if gold & missing_docs:
                cause = "document not indexed"
            elif t["type"] == "multi_hop" and gold & got and not gold <= got:
                cause = "multi-hop: only one of the papers retrieved"
            elif recall is not None and recall >= 0.5:
                cause = "answer in context, but system abstained"
            elif gold & got:
                cause = "right paper, wrong chunks retrieved"
            else:
                cause = "right paper not retrieved"
            abst_rows.append({"id": t["id"], "cause": cause, "context_recall": recall})
            outcome["abstained"] += 1
        else:
            acc = (big.get((t["id"], "answer_accuracy")) or {}).get("value")
            outcome["answered_correct (accuracy>=0.75)" if acc is not None and acc >= 0.75 else
                    "answered_partial (accuracy 0.25-0.5)" if acc is not None and acc >= 0.25 else
                    "answered_wrong (accuracy 0)" if acc is not None else "answered_unscored"] += 1
    S["answerable_outcomes"] = {"n": len(answerable), **outcome}
    S["abstention_causes"] = {"by_cause": Counter(a["cause"] for a in abst_rows), "items": abst_rows}

    # ---- retrieval: gold document in top-5
    hit = Counter()
    for t in answerable:
        if not t["source_files"]:
            continue
        gold = {int(f[:3]) for f in t["source_files"]}
        got = {doc_num(s) for s in resp[t["id"]]["sources"]}
        g = "multi_hop" if t["type"] == "multi_hop" else "single"
        hit[g + "_n"] += 1
        hit[g + "_any_gold_doc_in_top5"] += bool(gold & got)
        hit[g + "_all_gold_docs_in_top5"] += gold <= got
        hit[g + "_distinct_docs_in_top5_sum"] += len(got)
    S["retrieval_gold_doc"] = dict(hit)

    # ---- index content, from every cached endpoint response
    chunks, seen = [], Counter()
    for f in glob.glob(str(DATA / "raw" / "v1_*" / "*.json")):
        r = json.loads(Path(f).read_text())
        for c in ((r.get("response") or {}).get("contexts") or []) if isinstance(r.get("response"), dict) else []:
            chunks.append(c)
            n = doc_num(c.get("source", ""))
            if n:
                seen[n] += 1
    uniq = {c["text"]: c for c in chunks}
    refy = [c for c in uniq.values() if ref_density(c["text"]) >= 6]
    S["index"] = {"chunks_seen": len(chunks), "distinct_chunks": len(uniq),
                  "distinct_docs_retrieved": len(seen), "docs_never_retrieved": sorted(set(range(1, len(docs) + 1)) - set(seen)),
                  "reference_list_like_chunks": pct(len(refy), len(uniq)),
                  "reference_list_like_examples": [c["source"] + f" p.{c.get('page')}" for c in refy[:5]],
                  "chunk_chars_median": st.median(len(c["text"]) for c in uniq.values()),
                  "responses_with_duplicate_chunk_texts": sum(
                      len({c["text"] for c in r["contexts"]}) < len(r["contexts"]) for r in resp.values()),
                  "single_doc_top5_share": pct(sum(len(set(r["sources"])) == 1 for r in resp.values()), len(resp))}

    # ---- judge agreement
    agree = {}
    for m in ["faithfulness", "answer_accuracy", "answer_coverage", "context_recall"]:
        pairs = [(big[k]["value"], fast[k]["value"]) for k in big if k[1] == m and k in fast
                 and big[k]["value"] is not None and fast[k]["value"] is not None]
        if len(pairs) > 2:
            a, b = zip(*pairs)
            ma, mb = st.mean(a), st.mean(b)
            r = sum((x - ma) * (y - mb) for x, y in pairs) / (len(pairs) * st.pstdev(a) * st.pstdev(b) + 1e-12)
            agree[m] = {"n": len(pairs), "mean_big": round(ma, 2), "mean_fast": round(mb, 2), "pearson": round(r, 2),
                        "mean_abs_diff": round(st.mean(abs(x - y) for x, y in pairs), 2),
                        "same_side_of_0.5": round(sum((x >= .5) == (y >= .5) for x, y in pairs) / len(pairs), 2)}
    eb = [(i, big[(i, "expected_behavior")]["value"], (fast.get((i, "expected_behavior")) or {}).get("value"))
          for i in tests if (i, "expected_behavior") in big]
    agree["expected_behavior"] = {"n": len(eb), "agree": sum(a == b for _, a, b in eb)}
    S["judge_agreement"] = agree
    S["edge_cases"] = [{"id": i, "type": tests[i]["type"], "big": a, "fast": b,
                        "reason_big": big[(i, "expected_behavior")]["reason"]} for i, a, b in eb]

    # ---- system tests
    if sysr:
        S["system_tests"] = {}
        if "errors" in sysr:
            S["system_tests"]["errors"] = [{k: r[k] for k in ("test", "expected", "status")} |
                                           {"message": (r["body"] or "")[:160]} for r in sysr["errors"]]
            S["system_tests"]["errors_5xx_for_client_errors"] = [r["test"] for r in sysr["errors"] if (r["status"] or 0) >= 500]
        if "coverage" in sysr:
            c = sysr["coverage"]
            twin_slots = [sum(1 for n in x["retrieved"] if n == DUP_TWINS[x["file_num"]]) for x in c if x["file_num"] in DUP_TWINS]
            S["system_tests"]["coverage_by_title"] = {
                "n": len(c), "hit_at_1": sum(x["hit_at_1"] for x in c), "hit_at_5": sum(x["hit_at_5"] for x in c),
                "misses_at_5": [(x["file_num"], x["title"][:60]) for x in c if not x["hit_at_5"]],
                "duplicate_twin_slots_in_top5_mean": round(st.mean(twin_slots), 1) if twin_slots else None}
        for k in ("consistency", "multiturn", "robustness"):
            if k in sysr:
                S["system_tests"][k] = sysr[k]
        if "context" in sysr:
            S["system_tests"]["context_same_chunks_as_chat"] = pct(sum(x["same_chunks_as_chat"] for x in sysr["context"]),
                                                                   len(sysr["context"]))

    (RES / "summary.json").write_text(json.dumps(S, indent=1, ensure_ascii=False, default=str))

    # ---- markdown summary
    md = ["# LiteratureExplorer evaluation – summary (generated by scripts/07_analyze.py)\n",
          f"Test set: {S['testset']['n']} questions, {S['testset']['papers']} papers, {S['testset']['categories']}/28 categories. "
          f"Endpoint requests used in total: {S['endpoint_requests_total']}.\n",
          "## Ragas (judge: GPT OSS 120B)\n", "| metric | n | mean [95% CI] | median | single | multi-hop | edge |", "|---|---|---|---|---|---|---|"]
    for m, d in S["ragas_big"].items():
        g = d["by_group"]
        md.append(f"| {m} | {d['n']} | {d['mean']} {d['ci95']} | {d['median']} | "
                  + " | ".join(str(g.get(x, {}).get("mean", "-")) for x in ("single_paper", "multi_hop", "edge_case")) + " |")
    md += ["\n## Answerable questions\n", json.dumps(S["answerable_outcomes"]), "\n", json.dumps(S["abstention_causes"]["by_cause"]),
           "\n## Retrieval\n", json.dumps(S["retrieval_gold_doc"]), "\n", json.dumps({k: v for k, v in S["index"].items()}, default=str),
           "\n## Judge agreement\n", json.dumps(S["judge_agreement"]),
           "\n## Latency\n", json.dumps(S["latency"])]
    if "system_tests" in S:
        md += ["\n## Error handling\n", "| test | expected | status | message |", "|---|---|---|---|"]
        md += [f"| {e['test']} | {e['expected']} | {e['status']} | {e['message'][:90]} |" for e in S["system_tests"].get("errors", [])]
        md += ["\n", json.dumps(S["system_tests"].get("coverage_by_title", {}))]
    (RES / "summary.md").write_text("\n".join(md))

    # ---- figure (optional)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        ms = ["faithfulness", "answer_relevancy", "context_precision", "context_recall", "answer_accuracy"]
        labels = ["Faithfulness", "Answer\nrelevancy", "Context\nprecision", "Context\nrecall", "Answer\naccuracy"]
        fig, ax = plt.subplots(figsize=(6.4, 2.6))
        w = 0.38
        for j, (g, name, col) in enumerate([("single_paper", "single-paper", "#3b6ea8"), ("multi_hop", "multi-hop", "#d08c3a")]):
            vals = [S["ragas_big"][m]["by_group"].get(g, {}).get("mean", 0) for m in ms]
            ns = [S["ragas_big"][m]["by_group"].get(g, {}).get("n", 0) for m in ms]
            bars = ax.bar([i + (j - 0.5) * w for i in range(len(ms))], vals, w, label=name, color=col)
            for b, n in zip(bars, ns):
                ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.02, f"n={n}", ha="center", fontsize=6)
        ax.set_xticks(range(len(ms)))
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_ylim(0, 1.1)
        ax.set_ylabel("mean score", fontsize=8)
        ax.legend(fontsize=7, frameon=False, loc="upper right")
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        fig.savefig(RES / "ragas_by_group.png", dpi=200)
        print("Figure: data/results/ragas_by_group.png")
    except ImportError:
        print("matplotlib not installed: skipping figure")
    print("Wrote data/results/summary.json and summary.md")


if __name__ == "__main__":
    main()
