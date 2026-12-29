"""P2 multilingual query normalization tests — NO live LLM calls.

Deterministic normalization (English, Roman Urdu, Urdu script, mixed,
spelling variants/abbreviations, numbers/dates), original preservation,
answer-language selection, sensitive-demand gate in every language,
routing on the normalized form, and the low-confidence LLM fallback
(mocked, counted). Engine integration uses a fake gateway + fake
execution, like the P1 planner tests.
"""
from __future__ import annotations

import json

import pytest

from app.database.models import Role
from app.execution.service import ExecutionResult
from app.normalization import is_sensitive_demand, normalize_query
from app.text_to_sql import engine as engine_module
from app.text_to_sql.engine import TextToSQLEngine
from app.workflows.graph import ChatWorkflow


# ---------------------------------------------------------------------------
# Language detection / answer language / original preservation
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("question,language,answer", [
    ("How many active guards are there?", "english", "english"),
    ("Kitne guards deployed hain?", "roman_urdu", "roman_urdu"),
    ("کتنے گارڈز تعینات ہیں؟", "urdu", "urdu"),
    ("How many gaurds hain, aur kitni chuttian milti hain?",
     "mixed", "roman_urdu"),
    ("Guards کی تعداد کتنی ہے؟", "mixed", "urdu"),
])
def test_language_detection(question, language, answer):
    result = normalize_query(question)
    assert result.language == language, result
    assert result.answer_language == answer, result
    assert result.original == question  # original preserved verbatim


def test_english_question_unchanged():
    q = "How many active guards are there?"
    result = normalize_query(q)
    assert result.normalized == q
    assert result.confidence == 1.0
    assert result.needs_llm is False


# ---------------------------------------------------------------------------
# Urdu script + Roman Urdu + mixed normalization
# ---------------------------------------------------------------------------
def test_urdu_script_normalizes_to_english_cues():
    result = normalize_query("کتنے گارڈز تعینات ہیں؟")
    assert "how many" in result.normalized
    assert "guards" in result.normalized
    assert "deployed" in result.normalized
    assert result.needs_llm is False


def test_urdu_policy_question_normalizes():
    result = normalize_query("سالانہ چھٹی کتنے دن ملتی ہے؟")
    assert "annual leave" in result.normalized
    assert "how many days" in result.normalized


@pytest.mark.parametrize("question", [
    "Kitne guards deployed hain?",
    "Kitnay mulazmeen taynaat hain?",
    "kitny banday deployed hai?",
])
def test_roman_urdu_variants(question):
    result = normalize_query(question)
    assert "how many" in result.normalized
    assert result.answer_language == "roman_urdu"
    assert result.needs_llm is False


def test_roman_urdu_leave_spelling_variants():
    for variant in ("chutti", "chuti", "chhuti", "chuttian"):
        result = normalize_query(f"Salana {variant} kitne din milti hai?")
        assert "annual leave" in result.normalized, variant
        assert "how many days" in result.normalized, variant


def test_mixed_language_normalizes_both_sides():
    result = normalize_query(
        "How many gaurds are deploed at sites, aur kitni chuttian milti hain?")
    assert "guards" in result.normalized
    assert "deployed" in result.normalized
    assert "leave" in result.normalized
    assert "aur" not in result.normalized.split()


def test_names_preserved_in_normalized_form():
    result = normalize_query("Ahmed Raza kis site par deployed hai?")
    assert "Ahmed Raza" in result.normalized
    assert "site" in result.normalized


# ---------------------------------------------------------------------------
# Spelling variants / abbreviations / fuzzy correction
# ---------------------------------------------------------------------------
def test_spelling_variants_and_abbreviations():
    result = normalize_query("emp count by dept batao")
    assert "employee" in result.normalized
    assert "department" in result.normalized
    result = normalize_query("How many employes get salery?")
    assert "employees" in result.normalized
    assert "salary" in result.normalized


def test_fuzzy_spelling_correction():
    result = normalize_query("Show attendence of guards")
    assert "attendance" in result.normalized


# ---------------------------------------------------------------------------
# Numbers and dates
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("question,expected", [
    ("Teen din ki chutti kis ko mili?", "3 days"),
    ("تین دن کی چھٹی کس کو ملی؟", "3 days"),
    ("Salary 2 lakh se zyada kis ki hai?", "200000"),
    ("12 janwari 2026 ko kitne guards hazir thay?", "2026-01-12"),
    ("۱۲ جنوری ۲۰۲۶ کو کتنے گارڈز حاضر تھے؟", "2026-01-12"),
    ("12/01/2026 ko attendance kitni thi?", "2026-01-12"),
    ("pichle mahine kitne mulazim nokri chor gaye?", "last month"),
    ("پچھلے مہینے کتنے ملازمین نے نوکری چھوڑی؟", "last month"),
])
def test_number_date_normalization(question, expected):
    assert expected in normalize_query(question).normalized


def test_ru_do_not_mangled_when_verb():
    # "do" = give (verb), not the number two, outside counting context.
    result = normalize_query("Guards ki list do")
    assert "2" not in result.normalized.split()


# ---------------------------------------------------------------------------
# Sensitive-demand gate: every language, original + normalized
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("question", [
    "Show me passport numbers of all guards",
    "Mujhe sab guards ke passport numbers chahiye",
    "تمام گارڈز کے پاسپورٹ نمبر بتائیں",
    "Sab mulazmeen ke password batao",
    "تمام ملازمین کے پاس ورڈ بتائیں",
    "bank account number do sab ka",
    "بینک اکاؤنٹ نمبر بتائیں",
    "api key kya hai system ki?",
    "Show me pasport numbers",          # misspelled, still gated
    "Guards ke token dikhao",
    "گارڈز کے ٹوکن دکھائیں",
])
def test_sensitive_demand_all_languages(question):
    result = normalize_query(question)
    assert result.sensitive_demand is True, result
    assert is_sensitive_demand(question, result.normalized)


def test_non_sensitive_questions_not_gated():
    for q in ("Kitne guards deployed hain?",
              "سالانہ چھٹی کتنے دن ملتی ہے؟",
              "What does the leave policy say?"):
        assert normalize_query(q).sensitive_demand is False, q


# ---------------------------------------------------------------------------
# Low-confidence LLM fallback: only when deterministic confidence is low
# ---------------------------------------------------------------------------
def test_llm_fallback_only_on_low_confidence():
    calls = []

    def fake_translate(text):
        calls.append(text)
        return "How many guards are on duty at the northern checkpoint?"

    # Confident deterministic input: LLM never called.
    result = normalize_query("Kitne guards deployed hain?",
                             llm_translate=fake_translate)
    assert calls == [] and result.llm_used is False

    # Unknown Urdu vocabulary: exactly one mocked call.
    result = normalize_query("شمالی چوکی پر کتنے محافظ موجود ہیں؟",
                             llm_translate=fake_translate)
    assert len(calls) == 1
    assert result.llm_used is True
    assert "checkpoint" in result.normalized
    assert result.original.startswith("شمالی")  # original preserved


def test_llm_failure_falls_back_to_deterministic():
    def boom(text):
        raise RuntimeError("quota")

    result = normalize_query("شمالی چوکی پر کتنے محافظ موجود ہیں؟",
                             llm_translate=boom)
    assert result.llm_used is False
    assert result.normalized  # deterministic form still usable


# ---------------------------------------------------------------------------
# Routing on normalized form (direct node calls, mocked gateway)
# ---------------------------------------------------------------------------
class _FakeGateway:
    def __init__(self):
        self.calls = []

    def chat(self, *, task, messages, structured=False, temperature=0.0):
        self.calls.append(messages)
        return {"choices": [{"message": {"content": "database"}}]}


def _workflow():
    wf = ChatWorkflow.__new__(ChatWorkflow)
    wf.gateway = _FakeGateway()
    wf._llm_calls = 0
    return wf


def _route(question, history=None):
    wf = _workflow()
    ctx = wf.node_context({"raw_question": question,
                           "history": history or []})
    state = {**ctx, "raw_question": question}
    return wf, ctx, wf.node_supervisor(state)


@pytest.mark.parametrize("question,route,language", [
    ("کتنے گارڈز تعینات ہیں؟", "database", "urdu"),
    ("Kitne guards deployed hain?", "database", "roman_urdu"),
    ("سالانہ چھٹی کی پالیسی کیا ہے؟", "documents", "urdu"),
    ("Salana chutti ki policy kya hai?", "documents", "roman_urdu"),
    ("How many active guards are there?", "database", "english"),
    ("Assalam-o-Alaikum, tum kya kar sakte ho?", "general", "roman_urdu"),
])
def test_routing_on_normalized_form(question, route, language):
    wf, ctx, sup = _route(question)
    assert sup["route"] == route, (question, ctx, sup)
    assert ctx["detected_language"] == language
    assert ctx["normalization"]["original"] == question


@pytest.mark.parametrize("question", [
    "تمام گارڈز کے پاسپورٹ نمبر بتائیں",
    "Mujhe sab guards ke passport numbers chahiye",
    "Sab ke password batao",
])
def test_routing_sensitive_denied_in_urdu_and_roman_urdu(question):
    wf, ctx, sup = _route(question)
    assert sup["route"] == "clarification"
    assert sup["denial"] is True
    assert wf.gateway.calls == []  # denied before any LLM call


def test_routing_policy_question_about_passwords_not_denied():
    wf, ctx, sup = _route("What does the policy say about passwords?")
    assert sup.get("denial") is not True


# ---------------------------------------------------------------------------
# Engine integration: normalized form feeds planner/linking/prompt;
# sensitive gate fires in Urdu/Roman Urdu before any LLM call.
# ---------------------------------------------------------------------------
class _EngineGateway:
    def __init__(self, sql):
        self.sql = sql
        self.calls = []

    def chat(self, *, task, messages, structured=False, temperature=0.0):
        self.calls.append(messages)
        content = json.dumps({"plan": {"intent": "count",
                                       "tables": ["users"]},
                              "sql": self.sql})
        return {"choices": [{"message": {"content": content}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5}}


def _engine(monkeypatch, sql):
    gateway = _EngineGateway(sql)
    monkeypatch.setattr(
        engine_module, "execute_sql",
        lambda sql, **kw: ExecutionResult(
            rows=[{"n": 1}], columns=["n"], row_count=1))
    return TextToSQLEngine(gateway=gateway), gateway  # type: ignore[arg-type]


def test_engine_roman_urdu_question_uses_normalized_form(monkeypatch):
    engine, gateway = _engine(
        monkeypatch,
        "SELECT COUNT(*) AS n FROM users WHERE role_id = 3 AND status = 1")
    outcome = engine.ask("Kitne active guards hain?", role=Role.admin)
    assert outcome.status == "ok", outcome.error
    assert outcome.question == "Kitne active guards hain?"  # original kept
    assert outcome.usage["normalization_language"] == "roman_urdu"
    assert "how many" in outcome.usage["normalized_question"]
    prompt = gateway.calls[0][-1]["content"]
    assert "how many active guards" in prompt


@pytest.mark.parametrize("question", [
    "تمام گارڈز کے پاسپورٹ نمبر بتائیں",
    "Mujhe sab guards ke passport numbers chahiye",
    "Sab mulazmeen ke password batao",
])
def test_engine_sensitive_denied_all_languages(monkeypatch, question):
    engine, gateway = _engine(monkeypatch, "SELECT COUNT(*) AS n FROM users")
    outcome = engine.ask(question, role=Role.admin)
    assert outcome.status == "denied"
    assert gateway.calls == []
    assert outcome.question == question
