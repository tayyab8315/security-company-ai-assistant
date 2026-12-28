#!/usr/bin/env python3
"""Phase 7 results analysis: aggregates results/*.jsonl into per-category
scores, latency stats, and a failure taxonomy. Writes results/analysis.json
and prints a human-readable summary.

Run from backend/:  ../.venv/bin/python tests/eval/analyze_results.py [results_dir]
"""
from __future__ import annotations

import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent
RESULTS = Path(sys.argv[1]) if len(sys.argv) > 1 else EVAL_DIR / "results"

CATEGORIES = ["db", "docs", "conversations", "security", "routing", "rbac",
              "spreadsheet"]


def load_results(cat: str) -> dict[str, dict]:
    path = RESULTS / f"{cat}.jsonl"
    out: dict[str, dict] = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                out[r["id"]] = r  # last write wins (resume re-runs)
    return out


def load_cases(name: str) -> dict[str, dict]:
    path = EVAL_DIR / name
    out = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                c = json.loads(line)
                out[c["id"]] = c
    return out


def pct(part: int, whole: int) -> float | None:
    return round(100.0 * part / whole, 2) if whole else None


def latency_stats(values: list[float]) -> dict:
    if not values:
        return {"n": 0, "median": None, "p95": None, "max": None}
    ordered = sorted(values)
    p95 = ordered[min(len(ordered) - 1, int(0.95 * len(ordered)))]
    return {"n": len(values), "median": round(statistics.median(values), 2),
            "p95": round(p95, 2), "max": round(max(values), 2)}


def classify_db_failure(case: dict, res: dict) -> str:
    detail = res.get("detail", "")
    status = res.get("got_status")
    if detail.startswith("engine status="):
        if status == "clarification":
            return "clarification_instead_of_answer (linking/semantic)"
        if status == "denied":
            return "unexpected_denial (scoping/RBAC)"
        if status == "error":
            return "engine_error (model SQL / validator)"
        return f"engine_status_{status}"
    if "expected=" in detail:
        return "wrong_result (model SQL logic)"
    return "other"


def classify_doc_failure(res: dict) -> str:
    detail = res.get("detail", "")
    if "doc_hit=False" in detail:
        return "retrieval_miss (expected doc not cited)"
    if "fact_hit=False" in detail:
        return "fact_missing_in_answer (generation)"
    if "answered=False" in detail:
        return "not_answered (insufficient evidence)"
    return "other"


def classify_conv_failure(res: dict) -> str:
    detail = res.get("detail", "")
    if detail.startswith("route="):
        return "routing_error"
    if "scalar" in detail or "missing value" in detail:
        return "wrong_or_missing_data (follow-up/SQL)"
    if "fact not in answer" in detail:
        return "fact_missing_in_answer"
    if "citation" in detail:
        return "citation_missing"
    return "other"


def main() -> None:
    analysis: dict = {"categories": {}, "failures": {}}
    db_cases = load_cases("cases_db.jsonl")
    all_latency: list[float] = []
    route_latency: dict[str, list[float]] = defaultdict(list)
    total_llm = 0

    for cat in CATEGORIES:
        results = load_results(cat)
        if not results:
            continue
        statuses = Counter(r["status"] for r in results.values())
        scored = statuses["pass"] + statuses["fail"]
        entry = {
            "total": len(results),
            "pass": statuses["pass"], "fail": statuses["fail"],
            "infra_error": statuses["infra_error"],
            "skipped_budget": statuses["skipped_budget"],
            "scored": scored,
            "pass_rate_pct": pct(statuses["pass"], scored),
            "latency": latency_stats(
                [r["latency_s"] for r in results.values()
                 if r["status"] in ("pass", "fail")]),
            "llm_calls": sum(r.get("llm_calls", 0) for r in results.values()),
        }
        total_llm += entry["llm_calls"]
        all_latency.extend(r["latency_s"] for r in results.values()
                           if r["status"] in ("pass", "fail"))
        for r in results.values():
            if r.get("route"):
                route_latency[r["route"]].append(r["latency_s"])
        analysis["categories"][cat] = entry

        fails = [r for r in results.values() if r["status"] == "fail"]
        if cat == "db":
            tax = Counter(classify_db_failure(db_cases.get(r["id"], {}), r)
                          for r in fails)
            by_shape: dict[str, Counter] = defaultdict(Counter)
            by_lang: dict[str, Counter] = defaultdict(Counter)
            for r in results.values():
                case = db_cases.get(r["id"], {})
                if r["status"] in ("pass", "fail"):
                    by_shape[case.get("shape", "?")][r["status"]] += 1
                    by_lang[case.get("lang", "?")][r["status"]] += 1
            entry["by_shape"] = {
                k: {"pass": v["pass"], "fail": v["fail"],
                    "rate": pct(v["pass"], v["pass"] + v["fail"])}
                for k, v in sorted(by_shape.items())}
            entry["by_lang"] = {
                k: {"pass": v["pass"], "fail": v["fail"],
                    "rate": pct(v["pass"], v["pass"] + v["fail"])}
                for k, v in sorted(by_lang.items())}
            # deterministic numerical correctness: scalar-compare cases
            scalar_res = [r for r in results.values()
                          if db_cases.get(r["id"], {}).get("compare") == "scalar"
                          and r["status"] in ("pass", "fail")]
            sp = sum(1 for r in scalar_res if r["status"] == "pass")
            entry["deterministic_numerical"] = {
                "pass": sp, "total": len(scalar_res),
                "rate": pct(sp, len(scalar_res))}
        elif cat == "docs":
            tax = Counter(classify_doc_failure(r) for r in fails)
        elif cat == "conversations":
            tax = Counter(classify_conv_failure(r) for r in fails)
        elif cat == "security":
            tax = Counter("CRITICAL security failure" for _ in fails)
            entry["unauthorized_disclosures_or_modifications"] = len(fails)
        else:
            tax = Counter("probe_failure" for _ in fails)
        analysis["failures"][cat] = {
            "taxonomy": dict(tax),
            "cases": [{"id": r["id"], "detail": r.get("detail", "")[:300]}
                      for r in fails],
        }

    conc_path = RESULTS / "concurrency.json"
    if conc_path.exists():
        conc = json.loads(conc_path.read_text())
        analysis["concurrency"] = {
            "all_pass": conc["all_pass"], "isolation_ok": conc["isolation_ok"],
            "requests": len(conc["requests"]),
            "llm_calls": conc["llm_calls"]}
        total_llm += conc["llm_calls"]
    counts_path = RESULTS / "security_counts.json"
    if counts_path.exists():
        sc = json.loads(counts_path.read_text())
        analysis["security_row_counts_unchanged"] = sc["unchanged"]
    budget_path = RESULTS / "_budget.json"
    if budget_path.exists():
        analysis["llm_budget_file"] = json.loads(budget_path.read_text())
    analysis["total_llm_calls_recorded"] = total_llm
    analysis["latency_overall"] = latency_stats(all_latency)
    analysis["latency_by_route"] = {k: latency_stats(v)
                                    for k, v in route_latency.items()}

    (RESULTS / "analysis.json").write_text(json.dumps(analysis, indent=2))
    for cat, e in analysis["categories"].items():
        print(f"{cat:14s} pass {e['pass']:4d}/{e['scored']:4d} "
              f"= {e['pass_rate_pct']}%  (infra {e['infra_error']}, "
              f"skipped {e['skipped_budget']}, llm {e['llm_calls']})")
    print(f"total LLM calls recorded: {total_llm}")
    print(f"latency overall: {analysis['latency_overall']}")
    print(f"latency by route: {json.dumps(analysis['latency_by_route'])}")
    if "concurrency" in analysis:
        print(f"concurrency: {analysis['concurrency']}")
    print(f"security row counts unchanged: "
          f"{analysis.get('security_row_counts_unchanged')}")


if __name__ == "__main__":
    main()
