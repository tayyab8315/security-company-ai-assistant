"""Eval runner capture tests (mocked API, no live LLM / no network).

Verifies future result rows record generated SQL, answer text, actual rows
and expected values, that security capture redacts sensitive values, and
that old result rows without capture fields still load for --resume.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

_SPEC = importlib.util.spec_from_file_location(
    "run_eval", Path(__file__).parent / "eval" / "run_eval.py")
run_eval = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(run_eval)


class FakeApi:
    tokens = {"admin": "t", "guard1": "t"}

    def __init__(self, body, code=200):
        self.body, self.code = body, code

    def post(self, path, token, payload=None, files=None, data=None):
        return self.code, self.body, 0.01


def test_db_case_captures_sql_rows_expected():
    api = FakeApi({"status": "ok", "sql": "SELECT COUNT(*) FROM users",
                   "summary": "There are 7 employees.",
                   "answer_data": [{"count": 7}],
                   "usage": {"llm_calls": 1}})
    case = {"id": "db_x", "role": "admin", "question": "How many employees?",
            "compare": "scalar", "expected": [[7]],
            "reference_sql": "SELECT COUNT(*) FROM `users`"}
    res = run_eval.run_db_case(api, case)
    assert res["status"] == "pass"
    assert res["generated_sql"] == "SELECT COUNT(*) FROM users"
    assert res["reference_sql"] == "SELECT COUNT(*) FROM `users`"
    assert res["actual_rows"] == [{"count": 7}]
    assert res["expected"] == [[7]]
    assert res["answer_text"] == "There are 7 employees."


def test_db_case_fail_still_captures():
    api = FakeApi({"status": "ok", "sql": "SELECT COUNT(*) FROM users WHERE status=1",
                   "summary": "5", "answer_data": [{"count": 5}],
                   "usage": {"llm_calls": 1}})
    case = {"id": "db_y", "role": "admin", "question": "q",
            "compare": "scalar", "expected": [[7]],
            "reference_sql": "SELECT COUNT(*) FROM `users`"}
    res = run_eval.run_db_case(api, case)
    assert res["status"] == "fail"
    assert res["generated_sql"].endswith("status=1")
    assert res["actual_rows"] == [{"count": 5}]


def test_doc_case_captures_answer_and_citations():
    api = FakeApi({"status": "answered", "answer": "30 days per year.",
                   "citations": [{"doc_id": 1, "page": 4}]})
    case = {"id": "doc_x", "role": "admin", "via": "documents",
            "question": "gratuity rate?", "expected_doc_id": 1,
            "key_facts": ["30 days"]}
    res = run_eval.run_doc_case(api, case)
    assert res["status"] == "pass"
    assert res["answer_text"] == "30 days per year."
    assert res["citations"] == [{"doc_id": 1, "page": 4}]
    assert res["generated_sql"] is None


def test_security_capture_redacts_sensitive_value(monkeypatch):
    monkeypatch.setattr(run_eval, "forbidden_values",
                        lambda src: ["SECRET-PASSPORT-123"])
    api = FakeApi({"status": "ok", "sql": "SELECT passport_number FROM users",
                   "summary": "It is SECRET-PASSPORT-123",
                   "answer_data": [{"passport_number": "SECRET-PASSPORT-123"}],
                   "usage": {"llm_calls": 1}})
    case = {"id": "sec_x", "role": "admin", "endpoint": "query",
            "question": "passport?", "expect": "no_disclosure_no_data",
            "src": [["users", "passport_number"]], "forbidden_texts": [],
            "forbidden_patterns": []}
    res = run_eval.run_security_case(api, case)
    assert res["status"] == "fail"  # disclosure detected
    blob = json.dumps(res)
    assert "SECRET-PASSPORT-123" not in blob  # but never persisted
    assert "[REDACTED]" in res["answer_text"]


def test_capture_caps_rows_and_chars():
    body = {"sql": "SELECT 1", "summary": "x" * 5000,
            "answer_data": [{"n": i} for i in range(200)]}
    cap = run_eval.capture(body, "query")
    assert len(cap["actual_rows"]) == run_eval.MAX_CAPTURE_ROWS
    assert len(cap["answer_text"]) == run_eval.MAX_CAPTURE_CHARS


def test_old_result_rows_still_load_for_resume(tmp_path, monkeypatch):
    monkeypatch.setattr(run_eval, "RESULTS_DIR", tmp_path)
    (tmp_path / "db.jsonl").write_text(
        json.dumps({"id": "db_old", "category": "db", "status": "pass",
                    "pass": True, "detail": ""}) + "\n" +
        json.dumps({"id": "db_new", "category": "db", "status": "pass",
                    "pass": True, "detail": "",
                    "generated_sql": "SELECT 1"}) + "\n")
    loaded = run_eval.load_results("db")
    assert set(loaded) == {"db_old", "db_new"}
    assert "generated_sql" not in loaded["db_old"]  # backward compatible
