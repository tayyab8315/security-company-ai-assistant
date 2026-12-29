#!/usr/bin/env python3
"""P7 before/after: re-run the currently-failed original cases after P1-P6.

Labelled separately: results go to results/p7_failed_rerun.jsonl with
pass_number="p7_after_p1_p6"; the original category result files and
totals are NOT overwritten.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_eval as R  # noqa: E402

PACE = 2.0
EXECUTORS = {
    "security": R.run_security_case,
    "rbac": R.run_rbac_case,
    "docs": R.run_doc_case,
    "routing": R.run_routing_case,
    "db": R.run_db_case,
}
CATEGORIES = ["db", "docs", "conversations", "security", "routing", "rbac",
              "spreadsheet"]


# The 9 failures standing at P7 start (445 scored, 436 pass / 9 fail),
# before the P7 docs completion run added its own failures.
ORIGINAL_FAILED = {
    "db": ["db_leave_approval_policies_list_ru",
           "db_leave_approval_steps_fkgroup_users"],
    "docs": ["doc_1_07"],
    "conversations": ["conv_deployment#t4", "conv_ru#t3", "conv_hybrid#t1",
                      "conv_clarify#t2", "conv_filter_replace#t2",
                      "conv_fleet#t3"],
}


def current_failures() -> dict[str, list[str]]:
    return {k: list(v) for k, v in ORIGINAL_FAILED.items()}


def main() -> None:
    failures = current_failures()
    print(f"[p7-rerun] current failures: {failures}", flush=True)
    api = R.Api()
    code, _ = api.get("/ready", "")
    print(f"[p7-rerun] /ready -> {code}", flush=True)
    R.setup_users(api)
    budget = R.Budget(1300)
    print(f"[p7-rerun] budget used={budget.used}", flush=True)

    def record(res: dict) -> None:
        res["pass_number"] = "p7_after_p1_p6"
        budget.add(res.get("llm_calls", 0))
        R.append_result("p7_failed_rerun", res)
        print(f"[p7-rerun] {res['id']}: {res['status']} "
              f"(llm_total={budget.used}) {res.get('detail', '')[:100]}",
              flush=True)
        if res.get("llm_calls"):
            time.sleep(PACE)

    for category, ids in failures.items():
        if category == "conversations":
            wanted = set(ids)
            for seq in R.load_cases("cases_conversations.jsonl"):
                turn_ids = [f"{seq['id']}#t{i + 1}"
                            for i in range(len(seq["turns"]))]
                if not (set(turn_ids) & wanted):
                    continue
                for res in R.run_conversation(api, seq):
                    if res["id"] in wanted:
                        record(res)
                    else:
                        budget.add(res.get("llm_calls", 0))
            continue
        cases = {c["id"]: c
                 for c in R.load_cases(f"cases_{category}.jsonl")}
        for cid in ids:
            record(EXECUTORS[category](api, cases[cid]))
    print(f"[p7-rerun] DONE llm_total={budget.used}", flush=True)


if __name__ == "__main__":
    main()
