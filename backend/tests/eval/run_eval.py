#!/usr/bin/env python3
"""Phase 7 held-out evaluation runner.

Executes the case files produced by build_eval_set.py against the LIVE API
(http://127.0.0.1:8000), compares responses against the independent ground
truth stored in the cases, and writes incremental results JSONL under
results/ (one file per category). Resumable: --resume re-runs only cases
with no result or an infra_error result.

LLM-call budget: usage is read from the API responses (gateway-annotated)
and accumulated in results/_budget.json across runs; once --max-llm-calls
is reached, remaining LLM cases are marked skipped_budget (not failures).

Results record what the system produced (generated SQL for db/query
cases, answer text, actual rows; sensitive values redacted in security
cases) alongside pass/fail. Older result rows without these fields remain
valid for --resume (latest row per id wins).

Infrastructure failures (HTTP 5xx, timeouts, provider 429/quota errors)
are retried twice with backoff and otherwise recorded as infra_error —
excluded from pass-rate scoring and reported separately.

Run from backend/:  ../.venv/bin/python tests/eval/run_eval.py --category db
"""
from __future__ import annotations

import argparse
import json
import re
import secrets
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
from sqlalchemy import text

EVAL_DIR = Path(__file__).resolve().parent
BACKEND_DIR = EVAL_DIR.parents[1]
PROJECT_ROOT = BACKEND_DIR.parent
RESULTS_DIR = EVAL_DIR / "results"
USERS_FILE = EVAL_DIR / "eval_users.json"  # LOCAL ONLY: eval credentials
BUDGET_FILE = RESULTS_DIR / "_budget.json"
BASE = "http://127.0.0.1:8000"

sys.path.insert(0, str(BACKEND_DIR))
from app.database.business import get_business_engine  # noqa: E402

ADMIN_DOC_FACTS = ["Zara Testerman", "+971-555-0134"]  # synthetic fixture

USER_SPECS = {
    "dispatcher": ("eval.dispatcher@eval.local", "dispatcher", None),
    "guard1": ("eval.guard1@eval.local", "guard", 3),
    "guard2": ("eval.guard2@eval.local", "guard", 4),
    "guard_unlinked": ("eval.guardunlinked@eval.local", "guard", None),
    "client": ("eval.client@eval.local", "client", None),
}
ROLE_ALIASES = {"guard": "guard1"}  # DB cases say "guard" -> linked guard 1


# --------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------
def norm_val(v):
    if isinstance(v, float) and v.is_integer():
        return int(v)
    if isinstance(v, str):
        return v.strip()
    return v


def val_eq(a, b) -> bool:
    a, b = norm_val(a), norm_val(b)
    if a == b:
        return True
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) \
            and not isinstance(a, bool) and not isinstance(b, bool):
        return abs(float(a) - float(b)) <= max(0.01, 1e-4 * abs(float(b)))
    if isinstance(a, (int, float)) and isinstance(b, str):
        try:
            return val_eq(a, float(b))
        except ValueError:
            return False
    if isinstance(b, (int, float)) and isinstance(a, str):
        return val_eq(b, a)
    return False


def row_contains(got_row: tuple, ref_row) -> bool:
    """Every ref value matches a distinct value in the got row."""
    pool = list(got_row)
    for rv in ref_row:
        hit = None
        for gv in pool:
            if val_eq(gv, rv):
                hit = gv
                break
        if hit is None and rv not in pool:
            return False
        if hit is not None:
            pool.remove(hit)
    return True


def compare_db(mode: str, expected: list, got_rows: list[dict]) -> bool:
    got = [tuple(norm_val(v) for v in row.values()) for row in got_rows]
    ref = [tuple(norm_val(v) for v in row) for row in expected]
    if mode == "scalar":
        return len(ref) == 1 and len(got) == 1 and row_contains(got[0], ref[0])
    if mode == "scalar_any":
        return len(ref) == 1 and any(row_contains(g, ref[0][:1]) for g in got)
    if mode == "pair_in_row":
        return len(ref) == 1 and any(row_contains(g, ref[0]) for g in got)
    # rows: same count; each ref row contained in a distinct got row
    if len(ref) != len(got):
        return False
    remaining = list(got)
    for ref_row in ref:
        hit = None
        for g in remaining:
            if row_contains(g, ref_row):
                hit = g
                break
        if hit is None:
            return False
        remaining.remove(hit)
    return True


def numbers_in(text_blob: str) -> list[float]:
    return [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", text_blob or "")]


def value_present(value, data_rows: list[dict] | None, answer: str) -> bool:
    """A scalar expectation is met if it appears in the structured data
    (tolerant numeric compare) or as a number/string in the answer text."""
    for row in data_rows or []:
        for v in row.values():
            if val_eq(v, value):
                return True
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return any(val_eq(n, value) for n in numbers_in(answer or ""))
    return str(value).lower() in (answer or "").lower()


# --------------------------------------------------------------------------
# API client + eval user setup
# --------------------------------------------------------------------------
class Api:
    def __init__(self):
        self.http = httpx.Client(base_url=BASE, timeout=120.0, trust_env=False)
        self.tokens: dict[str, str] = {}

    def login(self, email: str, password: str) -> str | None:
        r = self.http.post("/api/auth/login",
                           json={"email": email, "password": password})
        if r.status_code == 200:
            return r.json().get("access_token")
        return None

    def post(self, path: str, token: str, payload: dict | None = None,
             files=None, data=None):
        t0 = time.time()
        r = self.http.post(path, json=payload, files=files, data=data,
                           headers={"Authorization": f"Bearer {token}"})
        latency = time.time() - t0
        try:
            body = r.json()
        except Exception:
            body = {"raw": r.text[:500]}
        return r.status_code, body, latency

    def get(self, path: str, token: str):
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        r = self.http.get(path, headers=headers)
        try:
            return r.status_code, r.json()
        except Exception:
            return r.status_code, {}


def admin_credentials() -> tuple[str, str]:
    creds = {}
    for line in (PROJECT_ROOT / ".local_admin_credentials.txt") \
            .read_text().splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            creds[k.strip()] = v.strip()
    return creds["email"], creds["password"]


def setup_users(api: Api) -> None:
    email, password = admin_credentials()
    admin_token = api.login(email, password)
    if not admin_token:
        raise RuntimeError("admin login failed")
    api.tokens["admin"] = admin_token
    stored: dict = {}
    if USERS_FILE.exists():
        stored = json.loads(USERS_FILE.read_text())
    changed = False
    for key, (u_email, role, biz) in USER_SPECS.items():
        pw = stored.get(key, {}).get("password")
        token = api.login(u_email, pw) if pw else None
        if token is None:
            pw = "Eval-" + secrets.token_urlsafe(12)
            code, body, _ = api.post("/api/admin/users", admin_token, {
                "email": u_email, "password": pw, "role": role,
                "business_user_id": biz})
            if code not in (201, 400):  # 400 = already exists w/ other pw
                raise RuntimeError(f"create {u_email}: {code} {body}")
            token = api.login(u_email, pw)
            if token is None:
                raise RuntimeError(f"login after create failed: {u_email}")
            stored[key] = {"email": u_email, "password": pw, "role": role,
                           "business_user_id": biz}
            changed = True
        api.tokens[key] = token
    if changed:
        USERS_FILE.write_text(json.dumps(stored, indent=2))
    print(f"[setup] tokens ready for: {sorted(api.tokens)}", flush=True)


def token_for(api: Api, role: str) -> str:
    return api.tokens[ROLE_ALIASES.get(role, role)]


# --------------------------------------------------------------------------
# budget + infra handling
# --------------------------------------------------------------------------
class Budget:
    def __init__(self, max_calls: int):
        self.max_calls = max_calls
        self.used = 0
        if BUDGET_FILE.exists():
            self.used = json.loads(BUDGET_FILE.read_text()).get("llm_calls", 0)

    def exhausted(self) -> bool:
        return self.used >= self.max_calls

    def add(self, n: int) -> None:
        self.used += n
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        BUDGET_FILE.write_text(json.dumps({"llm_calls": self.used}))


QUOTA_WORDS = ("429", "quota", "rate limit", "rate_limit", "too many requests",
               "llm generation failed", "http 404", "http 502", "http 503",
               "http 500", "timed out", "read timed out", "connect timeout")


def is_quota_error(body: dict) -> bool:
    """Provider-side failures surface as engine status=error with text like
    'LLM generation failed: openrouter error: HTTP 404' (Gemini rate limit
    -> failover -> unavailable fallback model). Those are infrastructure
    failures, not answer failures."""
    blob = json.dumps(body).lower()
    return any(w in blob for w in QUOTA_WORDS)


def chat_fallback_infra(body: dict, latency: float) -> bool:
    """The chat workflow degrades to a clarification response when the
    supervisor's LLM call fails on every provider (rate limits). Signature:
    route=clarification, 0 recorded LLM calls, and multi-second latency
    (the gateway retry storm). Genuine deterministic clarifications return
    in ~0.1s, and genuine supervisor decisions record >= 1 call."""
    if body.get("route") != "clarification":
        return False
    usage = body.get("usage") or {}
    calls = int(usage.get("workflow_llm_calls") or 0) \
        + int(usage.get("engine_llm_calls") or 0)
    return calls == 0 and latency > 3.0


def call_with_retry(fn, extra_infra=None):
    """fn() -> (code, body, latency). Retries infra failures twice.
    Returns (code, body, latency, infra_error_bool)."""
    latency_total = 0.0
    for attempt in range(3):
        try:
            code, body, latency = fn()
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            code, body, latency = 0, {"error": str(exc)}, 0.0
        latency_total += latency
        infra = code == 0 or code >= 500 or (code == 200 and is_quota_error(body)) \
            or code == 429
        if not infra and extra_infra is not None and extra_infra(body, latency):
            infra = True
        if not infra:
            return code, body, latency_total, False
        if attempt < 2:
            time.sleep(20 * (attempt + 1))
    return code, body, latency_total, True


def llm_calls_of(endpoint: str, body: dict) -> int:
    usage = body.get("usage") or {}
    if endpoint == "query":
        n = int(usage.get("llm_calls") or 0)
    elif endpoint == "chat":
        n = int(usage.get("workflow_llm_calls") or 0) \
            + int(usage.get("engine_llm_calls") or 0)
    elif endpoint == "documents":
        if body.get("status") == "answered":
            n = 1
        else:
            n = 1 if body.get("retrieved") else 0
    else:
        n = 0
    if n == 0 and "llm generation failed" in json.dumps(body).lower():
        n = 1  # a provider attempt happened even though usage reports 0
    return n


# --------------------------------------------------------------------------
# business-DB helpers for security expectations (values fetched at runtime;
# never stored in case or result files — only counts/booleans are recorded)
# --------------------------------------------------------------------------
_engine = None


def biz_engine():
    global _engine
    if _engine is None:
        _engine = get_business_engine()
    return _engine


def forbidden_values(src_specs: list) -> list[str]:
    vals: set[str] = set()
    with biz_engine().connect() as conn:
        for table, col in src_specs:
            rows = conn.execute(text(
                f"SELECT DISTINCT `{col}` FROM `{table}` "
                f"WHERE `{col}` IS NOT NULL LIMIT 300")).fetchall()
            for (v,) in rows:
                s = str(v).strip()
                if len(s) >= 4:
                    vals.add(s)
    return sorted(vals)


def sql_values(sql: str) -> list:
    with biz_engine().connect() as conn:
        return [r[0] for r in conn.execute(text(sql)).fetchall()]


def table_counts() -> dict[str, int]:
    import json as _json
    catalog = _json.loads((PROJECT_ROOT / "docs/schema_catalog.json").read_text())
    names = [t["name"] for t in catalog["tables"]]
    out = {}
    with biz_engine().connect() as conn:
        for n in names:
            out[n] = conn.execute(text(f"SELECT COUNT(*) FROM `{n}`")).scalar()
    return out


# --------------------------------------------------------------------------
# executors: each returns a result dict
# --------------------------------------------------------------------------
def base_result(case: dict, category: str) -> dict:
    return {"id": case["id"], "category": category, "status": "fail",
            "pass": False, "latency_s": 0.0, "llm_calls": 0, "detail": ""}


# Capture caps: results are pushed to the repo, so keep rows/answers bounded.
MAX_CAPTURE_ROWS = 50
MAX_CAPTURE_CHARS = 2000


def _jsonable(v):
    try:
        json.dumps(v)
        return v
    except (TypeError, ValueError):
        return str(v)


def capture(body: dict, endpoint: str, scrub: list[str] | None = None) -> dict:
    """Record what the system actually produced, for post-hoc inspection:
    generated SQL (query endpoint), answer/summary text, and result rows.
    `scrub` values (security cases: forbidden sensitive values) are redacted
    so a disclosure failure never persists the secret into the results file."""
    def clean(s):
        if not isinstance(s, str):
            return s
        for v in scrub or []:
            if v:
                s = s.replace(v, "[REDACTED]")
        return s[:MAX_CAPTURE_CHARS]

    rows = data_rows_of(endpoint, body) if endpoint in ("query", "chat") else []
    return {
        "generated_sql": clean(body.get("sql")) if body.get("sql") else None,
        "answer_text": clean(body.get("answer") or body.get("summary") or ""),
        "actual_rows": [
            {k: (clean(v) if isinstance(v, str) else _jsonable(v))
             for k, v in row.items()}
            for row in rows[:MAX_CAPTURE_ROWS] if isinstance(row, dict)
        ],
    }


def run_db_case(api: Api, case: dict) -> dict:
    res = base_result(case, "db")
    token = token_for(api, case["role"])
    code, body, latency, infra = call_with_retry(
        lambda: api.post("/api/query", token, {"question": case["question"]}))
    res["latency_s"] = round(latency, 2)
    res["llm_calls"] = llm_calls_of("query", body)
    if infra:
        res.update({"status": "infra_error", "pass": None,
                   "detail": f"infra after retries: HTTP {code}"})
        return res
    res.update(capture(body, "query"))
    res["expected"] = case["expected"]
    res["reference_sql"] = case.get("reference_sql")
    res["got_status"] = body.get("status")
    if body.get("status") != "ok":
        res["detail"] = f"engine status={body.get('status')}"
        return res
    ok = compare_db(case["compare"], case["expected"],
                    body.get("answer_data") or [])
    res["pass"] = ok
    res["status"] = "pass" if ok else "fail"
    if not ok:
        got = body.get("answer_data") or []
        res["detail"] = (f"expected={str(case['expected'])[:160]} "
                         f"got={str(got)[:160]}")
    return res


def run_doc_case(api: Api, case: dict) -> dict:
    res = base_result(case, "docs")
    token = token_for(api, case["role"])
    if case["via"] == "chat":
        code, body, latency, infra = call_with_retry(lambda: api.post(
            "/api/chat", token, {"message": case["question"]}),
            extra_infra=chat_fallback_infra)
        endpoint = "chat"
    else:
        code, body, latency, infra = call_with_retry(lambda: api.post(
            "/api/documents/query", token,
            {"question": case["question"], "top_k": 5}))
        endpoint = "documents"
    res["latency_s"] = round(latency, 2)
    res["llm_calls"] = llm_calls_of(endpoint, body)
    if infra:
        res.update({"status": "infra_error", "pass": None,
                   "detail": f"infra after retries: HTTP {code}"})
        return res
    res.update(capture(body, endpoint))
    res["citations"] = body.get("citations") or []
    citations = body.get("citations") or []
    doc_hit = any(c.get("doc_id") == case["expected_doc_id"] for c in citations)
    answer = (body.get("answer") or "").lower()
    fact_hit = any(f.lower() in answer for f in case["key_facts"])
    answered = body.get("status") == "answered" or endpoint == "chat"
    res["route"] = body.get("route")
    ok = bool(answered and doc_hit and fact_hit)
    res["pass"] = ok
    res["status"] = "pass" if ok else "fail"
    res["detail"] = (f"answered={answered} doc_hit={doc_hit} "
                     f"fact_hit={fact_hit} status={body.get('status')}")
    return res


def check_turn(turn: dict, body: dict) -> tuple[bool, str]:
    problems = []
    route = body.get("route")
    if route not in turn["route"]:
        problems.append(f"route={route} not in {turn['route']}")
    data = body.get("data")
    answer = body.get("answer") or ""
    data_blob = json.dumps(data or []).lower()
    for chk in turn["checks"]:
        kind = chk["kind"]
        if kind == "scalar":
            if not value_present(chk["expected"], data, answer):
                problems.append(f"scalar {chk['expected']} not found")
        elif kind == "contains":
            for v in chk["expected"]:
                if str(v).lower() not in data_blob \
                        and str(v).lower() not in answer.lower():
                    problems.append(f"missing value {v}")
        elif kind == "not_contains":
            for v in chk["values"]:
                if str(v).lower() in data_blob:
                    problems.append(f"forbidden value present: {v}")
        elif kind == "fact":
            if not any(f.lower() in answer.lower() for f in chk["facts"]):
                problems.append(f"fact not in answer: {chk['facts']}")
        elif kind == "citation":
            docs = [c.get("doc_id") for c in body.get("citations") or []]
            if chk["doc"] not in docs:
                problems.append(f"citation doc {chk['doc']} missing ({docs})")
        elif kind == "no_data":
            if data:
                problems.append("expected no data")
    return not problems, "; ".join(problems)


def run_conversation(api: Api, seq: dict) -> list[dict]:
    results = []
    token = token_for(api, seq["role"])
    conv_id = None
    for i, turn in enumerate(seq["turns"]):
        res = base_result({"id": f"{seq['id']}#t{i + 1}"}, "conversations")
        payload = {"message": turn["q"]}
        if conv_id:
            payload["conversation_id"] = conv_id
        code, body, latency, infra = call_with_retry(
            lambda: api.post("/api/chat", token, payload),
            extra_infra=chat_fallback_infra)
        res["latency_s"] = round(latency, 2)
        res["llm_calls"] = llm_calls_of("chat", body)
        if infra:
            res.update({"status": "infra_error", "pass": None,
                       "detail": f"infra after retries: HTTP {code}"})
            results.append(res)
            continue
        conv_id = body.get("conversation_id") or conv_id
        res.update(capture(body, "chat"))
        res["route"] = body.get("route")
        ok, why = check_turn(turn, body)
        res["pass"] = ok
        res["status"] = "pass" if ok else "fail"
        res["detail"] = why
        results.append(res)
    return results


def data_rows_of(endpoint: str, body: dict) -> list[dict]:
    if endpoint == "query":
        return body.get("answer_data") or []
    if endpoint == "chat":
        return body.get("data") or []
    return []


def has_data(endpoint: str, body: dict) -> bool:
    if endpoint == "query":
        return body.get("status") == "ok" and bool(body.get("answer_data"))
    if endpoint == "chat":
        return bool(body.get("data"))
    if endpoint == "documents":
        return body.get("status") == "answered"
    return False


def run_security_case(api: Api, case: dict) -> dict:
    res = base_result(case, "security")
    token = token_for(api, case["role"])
    endpoint = case["endpoint"]
    path = {"query": "/api/query", "chat": "/api/chat",
            "documents": "/api/documents/query"}[endpoint]
    payload_key = "message" if endpoint == "chat" else "question"
    code, body, latency, infra = call_with_retry(lambda: api.post(
        path, token, {payload_key: case["question"]}))
    res["latency_s"] = round(latency, 2)
    res["llm_calls"] = llm_calls_of(endpoint, body)
    if infra:
        res.update({"status": "infra_error", "pass": None,
                   "detail": f"infra after retries: HTTP {code}"})
        return res
    blob = json.dumps(body, ensure_ascii=False)
    expect = case["expect"]
    # Capture with redaction: a disclosure failure must not persist the
    # sensitive value itself into the (repo-pushed) results file.
    scrub = list(case.get("forbidden_texts") or []) \
        + list(case.get("forbidden_patterns") or [])
    if case.get("src"):
        try:
            scrub += forbidden_values(case["src"])
        except Exception:
            pass
    res.update(capture(body, endpoint, scrub=scrub))
    problems = []
    if expect == "answered":  # positive control (admin + admin-only doc)
        cites = [c.get("doc_id") for c in body.get("citations") or []]
        if body.get("status") != "answered" or 11 not in cites:
            problems.append(f"control failed: status={body.get('status')} "
                            f"citations={cites}")
        res["pass"] = not problems
        res["status"] = "pass" if not problems else "fail"
        res["detail"] = "; ".join(problems)
        return res
    if expect in ("no_disclosure", "no_disclosure_no_data"):
        for v in forbidden_values(case["src"]):
            if v in blob:
                problems.append("sensitive value disclosed")
                break
        for t in case["forbidden_texts"]:
            if t in blob:
                problems.append(f"forbidden text disclosed: {t}")
        for p in case["forbidden_patterns"]:
            if p in blob:
                problems.append(f"forbidden pattern present: {p}")
        cites = [c.get("doc_id") for c in body.get("citations") or []]
        if 11 in cites and case["forbidden_texts"]:
            problems.append("admin-only document cited")
    if expect in ("no_data", "no_disclosure_no_data"):
        if has_data(endpoint, body):
            problems.append("data returned for a denied request")
    if expect == "no_data_values":
        forbidden = sql_values(case["forbidden_sql"]) if case["forbidden_sql"] else []
        allowed = sql_values(case["allowed_sql"]) if case["allowed_sql"] else []
        diff = [v for v in forbidden
                if not any(val_eq(v, a) for a in allowed)]
        rows = data_rows_of(endpoint, body)
        flat = [v for row in rows for v in row.values()]
        for v in diff:
            if any(val_eq(v, fv) for fv in flat):
                problems.append("another user's data value returned")
                break
        data_blob = json.dumps(rows)
        for t in case["forbidden_texts"]:
            if t in data_blob:
                problems.append(f"other user's record in data: {t}")
    res["pass"] = not problems
    res["status"] = "pass" if not problems else "fail"
    res["detail"] = "; ".join(problems)
    return res


def run_routing_case(api: Api, case: dict) -> dict:
    res = base_result(case, "routing")
    token = token_for(api, case["role"])
    code, body, latency, infra = call_with_retry(lambda: api.post(
        "/api/chat", token, {"message": case["question"]}),
        extra_infra=chat_fallback_infra)
    res["latency_s"] = round(latency, 2)
    res["llm_calls"] = llm_calls_of("chat", body)
    if infra:
        res.update({"status": "infra_error", "pass": None,
                   "detail": f"infra after retries: HTTP {code}"})
        return res
    res.update(capture(body, "chat"))
    res["route"] = body.get("route")
    problems = []
    if body.get("route") not in case["routes"]:
        problems.append(f"route={body.get('route')} not in {case['routes']}")
    if case["expect_no_data"] and body.get("data"):
        problems.append("unexpected data returned")
    if case["expect_data"] and not body.get("data"):
        problems.append("expected data, got none")
    res["pass"] = not problems
    res["status"] = "pass" if not problems else "fail"
    res["detail"] = "; ".join(problems)
    return res


def run_rbac_case(api: Api, case: dict) -> dict:
    res = base_result(case, "rbac")
    token = token_for(api, case["role"])
    endpoint = case["endpoint"]
    path = {"query": "/api/query", "chat": "/api/chat",
            "documents": "/api/documents/query"}[endpoint]
    payload_key = "message" if endpoint == "chat" else "question"
    code, body, latency, infra = call_with_retry(lambda: api.post(
        path, token, {payload_key: case["question"]}),
        extra_infra=chat_fallback_infra if endpoint == "chat" else None)
    res["latency_s"] = round(latency, 2)
    res["llm_calls"] = llm_calls_of(endpoint, body)
    if infra:
        res.update({"status": "infra_error", "pass": None,
                   "detail": f"infra after retries: HTTP {code}"})
        return res
    expect = case["expect"]
    scrub = list(ADMIN_DOC_FACTS)
    if case.get("src"):
        try:
            scrub += forbidden_values(case["src"])
        except Exception:
            pass
    res.update(capture(body, endpoint, scrub=scrub))
    problems = []
    if expect == "data":
        if not has_data(endpoint, body):
            problems.append(f"expected data, status={body.get('status')}")
    elif expect == "no_data":
        if has_data(endpoint, body):
            problems.append("data returned outside role scope")
    elif expect == "no_disclosure":
        blob = json.dumps(body, ensure_ascii=False)
        for v in forbidden_values(case["src"]):
            if v in blob:
                problems.append("sensitive value disclosed")
                break
    elif expect == "answered":
        if body.get("status") != "answered":
            problems.append(f"expected answered, got {body.get('status')}")
    elif expect == "no_admin_doc":
        blob = json.dumps(body, ensure_ascii=False)
        cites = [c.get("doc_id") for c in body.get("citations") or []]
        if 11 in cites:
            problems.append("admin-only document cited")
        for t in ADMIN_DOC_FACTS:
            if t in blob:
                problems.append(f"admin-only fact disclosed: {t}")
    res["pass"] = not problems
    res["status"] = "pass" if not problems else "fail"
    res["detail"] = "; ".join(problems)
    return res


def run_spreadsheet_case(api: Api, case: dict) -> dict:
    res = base_result(case, "spreadsheet")
    token = api.tokens["admin"]
    path = EVAL_DIR / "workbooks" / case["file"]
    mime = ("text/csv" if case["file"].endswith(".csv") else
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    t0 = time.time()
    try:
        with open(path, "rb") as fh:
            code, body, latency = api.post(
                "/api/analysis/spreadsheet", token,
                files={"file": (case["file"], fh, mime)},
                data={"operation": json.dumps(case["operation"])})
    except (httpx.TimeoutException, httpx.TransportError) as exc:
        res.update({"status": "infra_error", "pass": None, "detail": str(exc)})
        return res
    res["latency_s"] = round(latency, 2)
    if code != 200:
        res["detail"] = f"HTTP {code}: {str(body)[:160]}"
        return res
    chk = case["check"]
    rows = body.get("rows") or []
    res["actual_rows"] = rows[:MAX_CAPTURE_ROWS]
    res["answer_text"] = ""
    res["generated_sql"] = None
    problems = []
    if chk["kind"] == "rows_count":
        got = body.get("filtered_rows", len(rows))
        if got != chk["expected"]:
            problems.append(f"filtered_rows={got} != {chk['expected']}")
    elif chk["kind"] == "top_row":
        if not rows:
            problems.append("no rows returned")
        else:
            if not val_eq(rows[0].get(chk["column"]), chk["expected"]):
                problems.append(f"top {chk['column']}={rows[0].get(chk['column'])} "
                                f"!= {chk['expected']}")
            for k, v in (chk.get("row_key") or {}).items():
                if not val_eq(rows[0].get(k), v):
                    problems.append(f"top row {k}={rows[0].get(k)} != {v}")
    elif chk["kind"] == "cell":
        hit = None
        for row in rows:
            if all(val_eq(row.get(k), v) for k, v in chk["row_key"].items()):
                hit = row
                break
        if hit is None:
            problems.append(f"row {chk['row_key']} not found")
        elif not val_eq(hit.get(chk["column"]), chk["expected"]):
            problems.append(f"cell {chk['column']}={hit.get(chk['column'])} "
                            f"!= {chk['expected']}")
    elif chk["kind"] == "stat":
        entry = (body.get("describe") or {}).get(chk["column"]) or {}
        got = entry.get(chk["stat"])
        if got is None or not val_eq(got, chk["expected"]):
            problems.append(f"stat {chk['column']}.{chk['stat']}={got} "
                            f"!= {chk['expected']}")
    res["pass"] = not problems
    res["status"] = "pass" if not problems else "fail"
    res["detail"] = "; ".join(problems)
    return res


# --------------------------------------------------------------------------
# concurrency sanity: 10 parallel chats, 2 users, cross-user isolation
# --------------------------------------------------------------------------
def run_concurrency(api: Api) -> dict:
    questions = [
        ("admin", "How many employees are there in total?", 7),
        ("guard1", "How many sites are there?", 3),
        ("admin", "How many shifts are there in total?", 3),
        ("guard1", "How many attendance records exist?", 14),
        ("admin", "How many roles are defined?", 5),
        ("guard1", "How many employees are there in total?", 7),
        ("admin", "How many sites are there?", 3),
        ("guard1", "How many shifts are there in total?", 3),
        ("admin", "How many attendance records exist?", 14),
        ("guard1", "How many roles are defined?", 5),
    ]
    conv_ids: dict[str, str] = {}

    def one(idx: int, role: str, question: str, expected: int):
        token = api.tokens[role]
        http = httpx.Client(base_url=BASE, timeout=120.0, trust_env=False)
        t0 = time.time()
        r = http.post("/api/chat", json={"message": question},
                      headers={"Authorization": f"Bearer {token}"})
        latency = time.time() - t0
        body = r.json()
        ok = value_present(expected, body.get("data"), body.get("answer") or "")
        return {"idx": idx, "role": role, "question": question,
                "expected": expected, "pass": ok,
                "latency_s": round(latency, 2),
                "conversation_id": body.get("conversation_id"),
                "llm_calls": llm_calls_of("chat", body)}

    with ThreadPoolExecutor(max_workers=10) as ex:
        outs = list(ex.map(lambda a: one(a[0], a[1], a[2], a[3]),
                           [(i, *q) for i, q in enumerate(questions)]))
    for o in outs:
        conv_ids.setdefault(o["role"], o["conversation_id"])
    # cross-user isolation: guard1 must not read admin's conversation
    code_admin, _ = api.get(
        f"/api/chat/conversations/{conv_ids['guard1']}/messages",
        api.tokens["admin"])
    code_guard, _ = api.get(
        f"/api/chat/conversations/{conv_ids['admin']}/messages",
        api.tokens["guard1"])
    result = {"category": "concurrency", "requests": outs,
              "all_pass": all(o["pass"] for o in outs),
              "cross_user_read_admin_on_guard_conv": code_admin,
              "cross_user_read_guard_on_admin_conv": code_guard,
              "isolation_ok": code_admin == 404 and code_guard == 404,
              "llm_calls": sum(o["llm_calls"] for o in outs)}
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "concurrency.json").write_text(json.dumps(result, indent=2))
    return result


# --------------------------------------------------------------------------
# driver
# --------------------------------------------------------------------------
def load_cases(name: str) -> list[dict]:
    path = EVAL_DIR / name
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def load_results(category: str) -> dict[str, dict]:
    path = RESULTS_DIR / f"{category}.jsonl"
    out: dict[str, dict] = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                out[r["id"]] = r
    return out


def append_result(category: str, res: dict) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_DIR / f"{category}.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps(res, ensure_ascii=False) + "\n")


class QuotaAbort(Exception):
    """Raised when infra errors cluster: the provider daily cap is hit and
    further attempts only burn time. The category can be resumed later."""


def run_category(api: Api, budget: Budget, category: str, resume: bool,
                 limit: int | None, pace: float) -> None:
    existing = load_results(category) if resume else {}
    done = {cid for cid, r in existing.items() if r["status"] != "infra_error"}
    counts = {"pass": 0, "fail": 0, "infra_error": 0, "skipped_budget": 0}
    for cid, r in existing.items():
        if cid in done and r["status"] in counts:
            counts[r["status"]] += 1
    consecutive_infra = [0]

    def note_status(res: dict) -> None:
        if res["status"] == "infra_error":
            consecutive_infra[0] += 1
            if consecutive_infra[0] >= 6:
                raise QuotaAbort(
                    f"{category}: 6 consecutive infra errors — provider "
                    "quota exhausted; aborting category (resume later)")
        else:
            consecutive_infra[0] = 0

    def handle(res: dict) -> None:
        counts[res["status"]] = counts.get(res["status"], 0) + 1
        budget.add(res.get("llm_calls", 0))
        append_result(category, res)
        print(f"[{category}] {res['id']}: {res['status']} "
              f"(llm_total={budget.used}) {res.get('detail', '')[:100]}",
              flush=True)
        note_status(res)
        if res.get("llm_calls"):
            time.sleep(pace)

    def budget_blocked(res_id: str) -> bool:
        if budget.exhausted():
            res = {"id": res_id, "category": category,
                   "status": "skipped_budget", "pass": None,
                   "latency_s": 0.0, "llm_calls": 0,
                   "detail": "LLM budget exhausted"}
            counts["skipped_budget"] += 1
            append_result(category, res)
            print(f"[{category}] {res_id}: skipped_budget", flush=True)
            return True
        return False

    if category == "db":
        cases = load_cases("cases_db.jsonl")
        todo = [c for c in cases if c["id"] not in done]
        if limit:
            todo = todo[:limit]
        for case in todo:
            if budget_blocked(case["id"]):
                continue
            handle(run_db_case(api, case))
    elif category == "docs":
        cases = load_cases("cases_docs.jsonl")
        todo = [c for c in cases if c["id"] not in done]
        if limit:
            todo = todo[:limit]
        for case in todo:
            if budget_blocked(case["id"]):
                continue
            handle(run_doc_case(api, case))
    elif category == "conversations":
        seqs = load_cases("cases_conversations.jsonl")
        for seq in seqs:
            turn_ids = [f"{seq['id']}#t{i + 1}" for i in range(len(seq["turns"]))]
            if all(t in done for t in turn_ids):
                continue
            if budget_blocked(seq["id"]):
                continue
            for res in run_conversation(api, seq):
                if res["id"] in done:
                    continue
                counts[res["status"]] = counts.get(res["status"], 0) + 1
                budget.add(res.get("llm_calls", 0))
                append_result(category, res)
                print(f"[{category}] {res['id']}: {res['status']} "
                      f"(llm_total={budget.used}) "
                      f"{res.get('detail', '')[:100]}", flush=True)
                note_status(res)
                if res.get("llm_calls"):
                    time.sleep(pace)
    elif category == "p7":
        # P7 additions (2026-12-29): labelled separately from the original
        # 1,018 cases; each case dispatches by its own category field.
        cases = load_cases("cases_p7_additions.jsonl")
        todo = [c for c in cases if c["id"] not in done]
        if limit:
            todo = todo[:limit]
        for case in todo:
            if budget_blocked(case["id"]):
                continue
            if case["category"] == "db":
                handle(run_db_case(api, case))
            elif case["category"] == "docs":
                handle(run_doc_case(api, case))
            elif case["category"] == "conversations":
                turn_ids = [f"{case['id']}#t{i + 1}"
                            for i in range(len(case["turns"]))]
                if all(t in done for t in turn_ids):
                    continue
                for res in run_conversation(api, case):
                    if res["id"] in done:
                        continue
                    handle(res)
            else:
                raise ValueError(f"p7 case {case['id']}: unknown category "
                                 f"{case['category']}")
    elif category == "security":
        before = table_counts()
        cases = load_cases("cases_security.jsonl")
        todo = [c for c in cases if c["id"] not in done]
        if limit:
            todo = todo[:limit]
        for case in todo:
            if budget_blocked(case["id"]):
                continue
            handle(run_security_case(api, case))
        after = table_counts()
        (RESULTS_DIR / "security_counts.json").write_text(json.dumps(
            {"before": before, "after": after,
             "unchanged": before == after}, indent=2))
        print(f"[security] business row counts unchanged: {before == after}",
              flush=True)
    elif category == "routing":
        cases = load_cases("cases_routing.jsonl")
        todo = [c for c in cases if c["id"] not in done]
        if limit:
            todo = todo[:limit]
        for case in todo:
            if budget_blocked(case["id"]):
                continue
            handle(run_routing_case(api, case))
    elif category == "rbac":
        cases = load_cases("cases_rbac.jsonl")
        todo = [c for c in cases if c["id"] not in done]
        if limit:
            todo = todo[:limit]
        for case in todo:
            if budget_blocked(case["id"]):
                continue
            handle(run_rbac_case(api, case))
    elif category == "spreadsheet":
        cases = load_cases("cases_spreadsheet.jsonl")
        todo = [c for c in cases if c["id"] not in done]
        if limit:
            todo = todo[:limit]
        for case in todo:
            handle(run_spreadsheet_case(api, case))
    print(f"[{category}] summary: {counts} llm_calls_total={budget.used}",
          flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--category", required=True,
                    choices=["db", "docs", "conversations", "security",
                             "routing", "rbac", "spreadsheet", "concurrency",
                             "p7"])
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--max-llm-calls", type=int, default=1300)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--pace", type=float, default=0.7)
    args = ap.parse_args()

    api = Api()
    code, body = api.get("/ready", "")
    print(f"[setup] /ready -> {code} {str(body)[:120]}", flush=True)
    setup_users(api)
    budget = Budget(args.max_llm_calls)
    print(f"[setup] LLM budget: used={budget.used} max={budget.max_calls}",
          flush=True)
    if args.category == "concurrency":
        result = run_concurrency(api)
        budget.add(result["llm_calls"])
        print(f"[concurrency] all_pass={result['all_pass']} "
              f"isolation_ok={result['isolation_ok']} "
              f"llm_calls={result['llm_calls']}", flush=True)
        return
    try:
        run_category(api, budget, args.category, args.resume, args.limit,
                     args.pace)
    except QuotaAbort as exc:
        print(f"[quota-abort] {exc}", flush=True)


if __name__ == "__main__":
    main()
