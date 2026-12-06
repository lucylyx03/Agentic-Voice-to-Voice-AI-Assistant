"""Retrieval ablation over A's `search_products` (Part E). `make eval-retrieval`.

Judged set: eval/retrieval/golden_queries.jsonl (pooled, LLM-judged; see build_golden_set.py).
Metrics per configuration: Recall@5, MRR@10, nDCG@10, filter-violation rate (must be 0), zero-result rate,
latency p50/p95. Not-carried queries are scored separately: how often the best score is below the 0.45 gate.
Writes eval/results/retrieval_ablation.md and retrieval_ablation.json.
"""
from __future__ import annotations

import json
import math
import statistics
import time
from pathlib import Path

import pandas as pd

from voice_commerce.config import settings
from voice_commerce.retrieval.search import search_products
from voice_commerce.schemas import ProductFilters, RagSearchInput

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
GATE = 0.45
CONFIGS = [("bm25", "bm25", False), ("vector", "vector", False), ("hybrid", "hybrid", False)]
if settings.reranker_model:
    CONFIGS.append(("hybrid + rerank", "hybrid", True))


def load_queries() -> list[dict]:
    return [json.loads(line) for line in (ROOT / "retrieval" / "golden_queries.jsonl").read_text().splitlines() if line.strip()]


def violations(hit, filters: dict, catalog: pd.DataFrame) -> list[str]:
    """Hard-filter violations of one hit, checked against the catalog row (not the hit itself)."""
    row = catalog.loc[hit.doc_id]
    bad = []
    if filters.get("max_price") is not None and pd.notna(row.price) and row.price > filters["max_price"] + 1e-9:
        bad.append("price")
    age = filters.get("child_age_years")
    if age is not None:
        lo, hi = row.age_min_years, row.age_max_years
        if (pd.notna(lo) and age < lo) or (pd.notna(hi) and age > hi):
            bad.append("age")
    if filters.get("brand") and filters["brand"].lower() not in str(row.brand or "").lower():
        bad.append("brand")
    return bad


def ndcg(ranked: list[str], rel: set[str], k: int = 10) -> float:
    dcg = sum(1 / math.log2(i + 2) for i, d in enumerate(ranked[:k]) if d in rel)
    ideal = sum(1 / math.log2(i + 2) for i in range(min(len(rel), k)))
    return dcg / ideal if ideal else 0.0


def pct(xs: list[float], q: float) -> float:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(q * (len(xs) - 1))))]


# Filter violations are counted over every returned hit, not only relevant ones: a hard filter (budget, age,
# material) must never leak a wrong product, whatever its rank.
def run_config(queries: list[dict], mode: str, rerank: bool, catalog: pd.DataFrame) -> dict:
    recall, mrr, nd, lat, zero, viol, n_hits = [], [], [], [], 0, 0, 0
    best_scores_nc, per_query = [], []
    for q in queries:
        inp = RagSearchInput(query=q["query"], filters=ProductFilters(**q["filters"]), k=10)
        t0 = time.perf_counter()
        out = search_products(inp, mode=mode, rerank=rerank)
        lat.append((time.perf_counter() - t0) * 1000)
        ranked = [h.doc_id for h in out.results]
        zero += not ranked
        for h in out.results:
            n_hits += 1
            viol += bool(violations(h, q["filters"], catalog))
        if q.get("expect_not_carried"):
            best_scores_nc.append(max((h.score for h in out.results), default=0.0))
            continue
        rel = set(q["relevant_doc_ids"])
        if not rel:
            continue
        r5 = len(rel & set(ranked[:5])) / min(len(rel), 5)
        rr = next((1 / (i + 1) for i, d in enumerate(ranked[:10]) if d in rel), 0.0)
        recall.append(r5)
        mrr.append(rr)
        nd.append(ndcg(ranked, rel))
        per_query.append({"qid": q["qid"], "recall@5": round(r5, 3), "rr": round(rr, 3)})
    return {
        "recall@5": statistics.mean(recall), "mrr@10": statistics.mean(mrr), "ndcg@10": statistics.mean(nd),
        "filter_violation_rate": viol / n_hits if n_hits else 0.0, "zero_result_rate": zero / len(queries),
        "latency_p50_ms": pct(lat, 0.5), "latency_p95_ms": pct(lat, 0.95),
        "not_carried_flagged": (sum(s < GATE for s in best_scores_nc) / len(best_scores_nc)) if best_scores_nc else None,
        "not_carried_best_score_mean": statistics.mean(best_scores_nc) if best_scores_nc else None,
        "queries_scored": len(recall), "per_query": per_query,
    }


# Not part of run_config on purpose: the per-category table only needs Recall@5, and keeping it separate
# means the main metrics do not depend on how the query categories are labelled.
def by_category(queries: list[dict], mode: str, rerank: bool) -> dict[str, float]:
    cats: dict[str, list[float]] = {}
    for q in queries:
        rel = set(q["relevant_doc_ids"])
        if q.get("expect_not_carried") or not rel:
            continue
        out = search_products(RagSearchInput(query=q["query"], filters=ProductFilters(**q["filters"]), k=10), mode=mode, rerank=rerank)
        got = {h.doc_id for h in out.results[:5]}
        cats.setdefault(q["category"], []).append(len(rel & got) / min(len(rel), 5))
    return {c: round(statistics.mean(v), 3) for c, v in cats.items()}


def main() -> None:
    OUT.mkdir(exist_ok=True)
    queries = load_queries()
    catalog = pd.read_parquet(settings.products_path).set_index("doc_id")
    results, cat_tables = {}, {}
    for name, mode, rerank in CONFIGS:
        results[name] = run_config(queries, mode, rerank, catalog)
        cat_tables[name] = by_category(queries, mode, rerank)
        print(name, {k: round(v, 3) for k, v in results[name].items() if isinstance(v, float)}, flush=True)
    (OUT / "retrieval_ablation.json").write_text(json.dumps({"configs": results, "recall@5_by_category": cat_tables}, indent=2))
    lines = ["# Retrieval ablation", "",
             f"{len(queries)} queries ({sum(not q.get('expect_not_carried') and bool(q['relevant_doc_ids']) for q in queries)} scored for relevance, "
             f"{sum(bool(q.get('expect_not_carried')) for q in queries)} not-in-catalog). Relevance: pooled top-10 of bm25 / vector / hybrid, "
             "labelled by an LLM judge (`eval/retrieval/judge_prompt.md`), not by humans.", "",
             "| Config | Recall@5 | MRR@10 | nDCG@10 | Filter violations | Zero-result | p50 ms | p95 ms |", "|---|---|---|---|---|---|---|---|"]
    for name, r in results.items():
        lines.append(f"| {name} | {r['recall@5']:.3f} | {r['mrr@10']:.3f} | {r['ndcg@10']:.3f} | {r['filter_violation_rate']:.1%} | "
                     f"{r['zero_result_rate']:.1%} | {r['latency_p50_ms']:.0f} | {r['latency_p95_ms']:.0f} |")
    if not settings.reranker_model:
        lines.append("| hybrid + rerank | not run: no reranker configured (`RERANKER_MODEL` empty) | | | | | | |")
    cats = sorted({c for t in cat_tables.values() for c in t})
    lines += ["", "## Recall@5 by query category", "", "| Config | " + " | ".join(cats) + " |", "|---|" + "---|" * len(cats)]
    for name, t in cat_tables.items():
        lines.append(f"| {name} | " + " | ".join(f"{t.get(c, float('nan')):.2f}" for c in cats) + " |")
    lines += ["", f"## Not-in-catalog queries (best score below the {GATE} gate counts as 'not carried')", "",
              "| Config | Flagged not carried | Mean best score |", "|---|---|---|"]
    for name, r in results.items():
        if r["not_carried_flagged"] is not None:
            lines.append(f"| {name} | {r['not_carried_flagged']:.0%} | {r['not_carried_best_score_mean']:.2f} |")
    lines.append("\nBM25 and vector scores are on different scales; the 0.45 gate is calibrated for hybrid only.")
    (OUT / "retrieval_ablation.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
