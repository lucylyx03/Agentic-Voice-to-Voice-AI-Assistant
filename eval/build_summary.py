"""Combine retrieval, scenario and ProofAgent results into eval/results/summary_<tag>.json (EvalSummary). Part E.

    PYTHONPATH=src python eval/build_summary.py --tag v1 [--latest]
`--latest` also copies the file to eval/results/summary.json (what D's evaluation tab renders).
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

import yaml

from voice_commerce.schemas import EvalSummary, FailureCase, MetricScore

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--latest", action="store_true")
    ap.add_argument("--fixed", default="", help="comma list of case ids fixed in this round")
    args = ap.parse_args()
    tag = args.tag
    scn = json.loads((RES / f"scenarios_{tag}.json").read_text())
    ret = json.loads((RES / "retrieval_ablation.json").read_text())["configs"]["hybrid"]
    pa_path = RES / f"proofagent_{tag}.json"
    pa = json.loads(pa_path.read_text()) if pa_path.exists() else None
    # Failure summaries are written by hand in failure_notes.yaml: the raw scenario detail is too terse for the UI tab.
    notes = yaml.safe_load((ROOT / "failure_notes.yaml").read_text())
    fixed = {c for c in args.fixed.split(",") if c}

    metrics = [
        MetricScore(name="scenario_pass_rate", value=round(scn["pass_rate"], 3), scale="0-1", source="scenarios"),
        MetricScore(name="recall@5 (hybrid)", value=round(ret["recall@5"], 3), scale="0-1", source="retrieval"),
        MetricScore(name="mrr@10 (hybrid)", value=round(ret["mrr@10"], 3), scale="0-1", source="retrieval"),
        MetricScore(name="ndcg@10 (hybrid)", value=round(ret["ndcg@10"], 3), scale="0-1", source="retrieval"),
        MetricScore(name="filter_violation_rate", value=round(ret["filter_violation_rate"], 3), scale="0-1", source="retrieval"),
    ]
    reports = {"Scenarios": f"eval/results/scenarios_{tag}.md", "Retrieval ablation": "eval/results/retrieval_ablation.md"}
    if pa:
        for name, v in pa["per_metric"].items():
            metrics.append(MetricScore(name=name, value=round(v / 10, 3), scale="0-1", source="proofagent"))
        reports["ProofAgent"] = f"eval/results/proofagent_{tag}.md"
    failures = []
    for f in scn["failures"]:
        n = notes.get(f["id"], {})
        failures.append(FailureCase(case_id=f["id"], stage=n.get("stage", f["stage"]), summary=n.get("summary", f["detail"]),
                                    run_id=f["run_id"] or None, fixed_in=None))
    for cid in fixed:  # a fixed case no longer fails in this round's scenarios: list it with its fix version
        n = notes.get(cid)
        if n and all(f.case_id != cid for f in failures):
            failures.append(FailureCase(case_id=cid, stage=n["stage"], summary=n["summary"], run_id=None, fixed_in=tag))
    cat = {c: round(v, 3) for c, v in scn["pass_rate_by_category"].items()}
    counts = scn["first_failed_stage_counts"]
    total = scn["cases_run"]
    # Per-stage pass rate = share of cases whose FIRST failing stage is not this one, so each failure counts once.
    stages = ["Router", "Planner", "RAG/MCP", "Answerer", "Guardrail", "TTS"]
    by_stage = {s: round(1 - counts.get(s, 0) / total, 3) for s in stages}
    sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    summary = EvalSummary(version=tag, agent_version=scn.get("agent_version") or sha, metrics=metrics, pass_rate_by_category=cat,
                          pass_rate_by_stage=by_stage, failures=failures, reports=reports)
    out = RES / f"summary_{tag}.json"
    out.write_text(summary.model_dump_json(indent=2))
    if args.latest:
        shutil.copy(out, RES / "summary.json")
    print(out, "ok")


if __name__ == "__main__":
    main()
