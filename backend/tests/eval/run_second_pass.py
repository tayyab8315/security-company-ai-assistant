#!/usr/bin/env python3
"""Labelled second pass: re-run ONLY first-pass failed cases.

First-pass results are preserved in results/first_pass/. Failed rows were
removed from the live result files; this script re-executes exactly those
case ids (conversations: whole sequences containing a failed turn, only
failed turns recorded) and appends fresh results + budget accounting.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_eval as R  # noqa: E402

PACE = 10.0
EXECUTORS = {
    "security": R.run_security_case,
    "rbac": R.run_rbac_case,
    "docs": R.run_doc_case,
    "routing": R.run_routing_case,
    "db": R.run_db_case,
}


def failed_ids(category: str) -> list[str]:
    path = R.RESULTS_DIR / "first_pass" / f"{category}.jsonl"
    latest: dict[str, dict] = {}
    for line in path.read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            latest[row["id"]] = row
    return [cid for cid, r in latest.items() if r["status"] == "fail"]


def main() -> None:
    api = R.Api()
    code, _ = api.get("/ready", "")
    print(f"[second-pass] /ready -> {code}", flush=True)
    R.setup_users(api)
    budget = R.Budget(1300)
    print(f"[second-pass] budget used={budget.used}", flush=True)

    for category in ["security", "rbac", "docs", "routing", "db"]:
        ids = failed_ids(category)
        cases = {c["id"]: c for c in R.load_cases(f"cases_{category}.jsonl")}
        for cid in ids:
            res = EXECUTORS[category](api, cases[cid])
            res["pass_number"] = 2
            budget.add(res.get("llm_calls", 0))
            R.append_result(category, res)
            print(f"[{category}] {cid}: {res['status']} "
                  f"(llm_total={budget.used}) {res.get('detail', '')[:100]}",
                  flush=True)
            if res.get("llm_calls"):
                time.sleep(PACE)

    # Conversations: re-run sequences with failed turns; record failed turns.
    ids = set(failed_ids("conversations"))
    for seq in R.load_cases("cases_conversations.jsonl"):
        turn_ids = [f"{seq['id']}#t{i + 1}" for i in range(len(seq["turns"]))]
        if not (set(turn_ids) & ids):
            continue
        for res in R.run_conversation(api, seq):
            budget.add(res.get("llm_calls", 0))
            if res["id"] in ids:
                res["pass_number"] = 2
                R.append_result("conversations", res)
                print(f"[conversations] {res['id']}: {res['status']} "
                      f"(llm_total={budget.used}) {res.get('detail', '')[:100]}",
                      flush=True)
            if res.get("llm_calls"):
                time.sleep(PACE)
    print(f"[second-pass] DONE llm_total={budget.used}", flush=True)


if __name__ == "__main__":
    main()
