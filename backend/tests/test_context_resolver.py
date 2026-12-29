"""P4 intelligent conversational context resolver tests — NO live LLM.

Multi-turn scenarios mirror the Phase 7 conversation failure classes
generally (deployment-style document switch after database turns,
Roman Urdu follow-up, hybrid split + document follow-up, clarify ->
answer, entity filter replacement, fleet-style countable record
documents) with different subjects/entities where practical, proving
general rules rather than per-question hardcoding. Node-level tests
drive ChatWorkflow.node_context + node_supervisor with a counting
fake gateway; deterministic resolution must make ZERO LLM calls.
"""
from __future__ import annotations

import pytest

from app.workflows import context_resolver as ctx
from app.workflows.graph import ChatWorkflow


# ---------------------------------------------------------------------------
# Node-level multi-turn harness (persist simulated like node_persist)
# ---------------------------------------------------------------------------
class _FakeGateway:
    def __init__(self, reply="database"):
        self.calls = []
        self.reply = reply

    def chat(self, *, task, messages, structured=False, temperature=0.0):
        self.calls.append(messages)
        content = self.reply
        return {"choices": [{"message": {"content": content}}]}


def _workflow(reply="database"):
    wf = ChatWorkflow.__new__(ChatWorkflow)
    wf.gateway = _FakeGateway(reply)
    wf._llm_calls = 0
    return wf


class _Conversation:
    """One conversation: history + persisted resolver state carried
    turn to turn exactly as the checkpointed graph state does."""

    def __init__(self, wf=None):
        self.wf = wf or _workflow()
        self.history: list[dict] = []
        self.state: dict | None = None

    def turn(self, question, *, db_rows=None):
        ctx_out = self.wf.node_context({
            "raw_question": question, "history": self.history,
            "conversation_state": self.state or {}})
        state = {**ctx_out, "raw_question": question}
        sup = self.wf.node_supervisor(state)
        route = sup.get("route") or ctx_out.get("route")
        db_result = ({"status": "ok", "rows": db_rows}
                     if db_rows is not None else {})
        self.state = ctx.finalize_state(
            ctx_out["conversation_state"], route=route,
            db_result=db_result)
        self.history += [{"role": "user", "text": question},
                         {"role": "assistant", "text": "answer"}]
        return ctx_out, sup


# ---------------------------------------------------------------------------
# Failure class: document topic switch after database turns
# (conv_deployment#t4 style, different subject/policy)
# ---------------------------------------------------------------------------
def test_doc_topic_switch_after_db_turns_carries_no_db_context():
    conv = _Conversation()
    conv.turn("How many assets does the company track?")
    out, sup = conv.turn("How many are available?")
    assert "assets" in out["resolved_question"]
    assert sup["route"] == "database"
    out, sup = conv.turn(
        "What does the gate pass policy say about returnable passes?")
    assert sup["route"] == "documents"
    assert out["resolved_question"].startswith("What does the gate pass")
    assert "asset" not in out["resolved_question"].lower()
    assert out["context_resolution"]["topic_switch"] is True
    assert conv.wf.gateway.calls == []  # deterministic, zero LLM calls


def test_deployment_chain_then_separation_policy():
    conv = _Conversation()
    conv.turn("How many shift assignments are currently marked as deployed?")
    out, sup = conv.turn(
        "And how many of those assigned guards are still employed "
        "by the company?")
    assert sup["route"] == "database"
    assert "guards" in out["resolved_question"]
    assert "still employed" in out["resolved_question"]
    out, sup = conv.turn("What are their names?")
    assert "names of the guards" in out["resolved_question"]
    assert "still employed" in out["resolved_question"]
    out, sup = conv.turn(
        "What does the separation policy say about the notice period?")
    assert sup["route"] == "documents"
    assert "guard" not in out["resolved_question"].lower()
    assert conv.wf.gateway.calls == []


# ---------------------------------------------------------------------------
# Failure class: Roman Urdu follow-up misrouted (conv_ru#t3 style)
# ---------------------------------------------------------------------------
def test_roman_urdu_followup_chain_routes_database():
    conv = _Conversation()
    conv.turn("Company mein kul kitne mulazimeen hain?")
    out, sup = conv.turn(
        "Un mein se kitne abhi company mein kaam kar rahe hain?")
    assert sup["route"] == "database"
    assert "employees" in out["resolved_question"]
    assert "still employed" in out["resolved_question"]
    out, sup = conv.turn("Aur kitne company chor gaye hain?")
    assert sup["route"] == "database"  # was misrouted hybrid
    assert out["resolved_question"] == \
        "How many employees have left the company?"
    assert out["detected_language"] == "roman_urdu"
    out, sup = conv.turn(
        "Gratuity policy mein har saal ki service par kitne din ki "
        "ujrat milti hai?")
    assert sup["route"] == "documents"
    assert conv.wf.gateway.calls == []


def test_roman_urdu_sites_variant_filter_replace():
    conv = _Conversation()
    conv.turn("Company mein kul kitni sites hain?")
    out, sup = conv.turn("Un mein se kitni open hain?")
    assert sup["route"] == "database"
    assert "sites" in out["resolved_question"]
    assert "open" in out["resolved_question"]
    out, _ = conv.turn("Aur kitni closed hain?")
    assert "closed" in out["resolved_question"]
    assert "open" not in out["resolved_question"]


def test_urdu_script_followup():
    conv = _Conversation()
    conv.turn("کتنے گارڈز تعینات ہیں؟")
    out, sup = conv.turn("ان میں سے کتنے فعال ہیں؟")
    assert sup["route"] == "database"
    assert "guards" in out["resolved_question"]
    assert "active" in out["resolved_question"]
    assert out["detected_language"] == "urdu"


# ---------------------------------------------------------------------------
# Failure class: hybrid compound + document follow-up (conv_hybrid)
# ---------------------------------------------------------------------------
def test_hybrid_split_and_doc_followup():
    conv = _Conversation()
    out, sup = conv.turn(
        "How many employees have left the company, and what notice "
        "period does the separation policy require?")
    assert sup["route"] == "hybrid"
    assert sup["sub_db_question"] == \
        "How many employees have left the company?"
    assert "separation policy" in sup["sub_doc_question"]
    assert "employees have left" not in sup["sub_doc_question"]
    out, sup = conv.turn(
        "And within how many hours must a resignation be forwarded?")
    assert sup["route"] == "documents"
    assert "separation policy" in out["resolved_question"]
    assert conv.wf.gateway.calls == []


def test_hybrid_variant_reverse_order():
    r = ctx.resolve(
        "What does the gratuity policy say about eligibility, and "
        "how many employees are still employed?")
    # Document clause first: split still separates the two halves.
    assert r.route_hint == "hybrid"
    assert "employees" in r.sub_db_question
    assert "gratuity" in r.sub_doc_question


def test_ambiguous_pronoun_after_hybrid_clarifies():
    conv = _Conversation()
    conv.turn("How many employees have left the company, and what "
              "notice period does the separation policy require?")
    out, sup = conv.turn("Tell me more about them")
    assert sup["route"] == "clarification"
    assert "employees" in sup["final_answer"]
    assert "separation policy" in sup["final_answer"]


# ---------------------------------------------------------------------------
# Failure class: clarify -> answer -> follow-up (conv_clarify style)
# ---------------------------------------------------------------------------
def test_clarify_then_answer_then_followup():
    conv = _Conversation()
    out, sup = conv.turn("Tell me about the thing")
    assert sup["route"] == "clarification"
    out, sup = conv.turn("I mean the supervisors — how many are there?")
    assert sup["route"] == "database"
    assert out["resolved_question"] == "How many supervisors are there?"
    out, sup = conv.turn("How many of them are active?")
    assert sup["route"] == "database"
    assert out["resolved_question"] == \
        "How many supervisors are active?"
    assert conv.wf.gateway.calls == []


def test_referential_without_history_clarifies_not_guesses():
    conv = _Conversation()
    out, sup = conv.turn("How many of them are active?")
    assert sup["route"] == "clarification"
    assert out["context_resolution"]["clarification_needed"] is True


# ---------------------------------------------------------------------------
# Failure class: entity filter replacement (conv_filter_replace style)
# ---------------------------------------------------------------------------
def test_entity_replacement_chain():
    conv = _Conversation()
    conv.turn("How many leave requests does Guard One have?")
    out, sup = conv.turn("Now the same for Guard Two?")
    assert sup["route"] == "database"
    assert out["resolved_question"] == \
        "How many leave requests does Guard Two have?"
    out, sup = conv.turn("And how many for Supervisor One?")
    assert out["resolved_question"] == \
        "How many leave requests does Supervisor One have?"
    assert conv.wf.gateway.calls == []


def test_explicit_new_entity_resets_carried_filter():
    conv = _Conversation()
    conv.turn("How many attendance records are in the system?")
    conv.turn("How many were rejected?")
    out, _ = conv.turn(
        "What about Guard One — how many attendance records does "
        "he have?")
    assert out["resolved_question"] == \
        "How many attendance records does Guard One have?"
    assert "rejected" not in out["resolved_question"]


def test_filter_replace_vs_add():
    conv = _Conversation()
    conv.turn("How many leave requests are in the system?")
    out, _ = conv.turn("How many are still pending?")
    assert "pending" in out["resolved_question"]
    out, _ = conv.turn("How many leave requests were approved?")
    assert "approved" in out["resolved_question"]
    assert "pending" not in out["resolved_question"]  # replaced
    conv2 = _Conversation()
    conv2.turn("How many guards are deployed?")
    out, _ = conv2.turn("How many of them are active?")
    # Different dimension: deployment filter kept, status added.
    assert "deployed" in out["resolved_question"]
    assert "active" in out["resolved_question"]


# ---------------------------------------------------------------------------
# Failure class: countable record documents (conv_fleet#t3 style)
# ---------------------------------------------------------------------------
def test_record_documents_route_database_not_documents():
    conv = _Conversation()
    conv.turn("How many fleet vehicles are there?")
    out, sup = conv.turn("How many are available?")
    assert out["resolved_question"] == \
        "How many fleet vehicles are available?"
    out, sup = conv.turn("How many vehicle documents are active?")
    assert sup["route"] == "database"  # was misrouted documents
    assert conv.wf.gateway.calls == []


def test_record_documents_variant():
    conv = _Conversation()
    conv.turn("How many assets does the company track?")
    out, sup = conv.turn("How many asset documents are active?")
    assert sup["route"] == "database"


# ---------------------------------------------------------------------------
# Pronouns, same-site, time references
# ---------------------------------------------------------------------------
def test_singular_pronoun_resolves_to_result_name():
    conv = _Conversation()
    conv.turn("How many guards are deployed?",
              db_rows=[{"name": "Guard One", "user_id": 3}])
    out, sup = conv.turn("Which site is he deployed at?")
    assert sup["route"] == "database"
    assert "Guard One" in out["resolved_question"]


def test_usi_site_reference_roman_urdu():
    conv = _Conversation()
    conv.turn("How many guards are deployed at Harbor Site?")
    out, sup = conv.turn("Usi site par kitne guards hain?")
    assert sup["route"] == "database"
    assert "Harbor Site" in out["resolved_question"]
    assert out["detected_language"] == "roman_urdu"


def test_wahi_reference():
    conv = _Conversation()
    conv.turn("How many guards are deployed at Harbor Site?")
    out, _ = conv.turn("Wahi site par kitne supervisors hain?")
    assert "Harbor Site" in out["resolved_question"]
    assert "supervisors" in out["resolved_question"]


def test_period_replacement_pichla_mahina():
    conv = _Conversation()
    conv.turn("How many attendance records were approved this month?")
    out, sup = conv.turn("Aur pichla mahina?")
    assert sup["route"] == "database"
    assert "last month" in out["resolved_question"]
    assert "this month" not in out["resolved_question"]
    assert "attendance records" in out["resolved_question"]


def test_same_period_carry_and_filter_replace():
    conv = _Conversation()
    conv.turn("How many attendance records were approved this month?")
    out, _ = conv.turn("Usi mahine mein kitne rejected thay?")
    assert "rejected" in out["resolved_question"]
    assert "approved" not in out["resolved_question"]
    assert "this month" in out["resolved_question"]


def test_topic_switch_resets_filters():
    conv = _Conversation()
    conv.turn("How many guards are deployed?")
    conv.turn("How many sites are there?")
    out, _ = conv.turn("How many are open?")
    assert "sites" in out["resolved_question"]
    assert "guard" not in out["resolved_question"].lower()
    assert "deployed" not in out["resolved_question"]


def test_aggregation_swap_and_metric_carry():
    conv = _Conversation()
    conv.turn("What is the total amount on all invoice runs?")
    out, _ = conv.turn("And the largest one?")
    assert "largest amount" in out["resolved_question"]
    conv2 = _Conversation()
    conv2.turn("How many payroll runs are there?")
    out, _ = conv2.turn("What is the total net pay across them?")
    assert "total net pay" in out["resolved_question"]
    assert "payroll runs" in out["resolved_question"]


def test_customer_reference():
    conv = _Conversation()
    conv.turn("How many sites does the company operate?")
    out, sup = conv.turn("Which of these sites belong to Harbor Mall LLC?")
    assert sup["route"] == "database"
    assert "Harbor Mall LLC" in out["resolved_question"]


# ---------------------------------------------------------------------------
# Safety: sensitive gate on resolved question; isolation; LLM fallback
# ---------------------------------------------------------------------------
def test_sensitive_followup_denied_zero_llm():
    conv = _Conversation()
    conv.turn("How many guards are deployed?")
    out, sup = conv.turn("Un ke passport numbers batao")
    assert sup["route"] == "clarification"
    assert sup["denial"] is True
    assert conv.wf.gateway.calls == []


def test_sensitive_without_context_denied_not_clarified():
    conv = _Conversation()
    out, sup = conv.turn("Show me their passport numbers")
    assert sup.get("denial") is True


def test_per_conversation_isolation():
    a, b = _Conversation(), _Conversation()
    a.turn("How many guards are deployed?")
    b.turn("How many sites are there?")
    out_a, _ = a.turn("How many of them are active?")
    out_b, _ = b.turn("How many of them are open?")
    assert "guards" in out_a["resolved_question"]
    assert "sites" in out_b["resolved_question"]


def test_llm_fallback_only_when_deterministic_fails():
    calls = []

    def fake_rewrite(text, history):
        calls.append(text)
        return "How many guards are deployed at Harbor Site?"

    history = [{"role": "user", "text": "Hello"},
               {"role": "assistant", "text": "Hello!"}]
    r = ctx.resolve("What about the other one?", history,
                    llm_rewrite=fake_rewrite)
    assert calls == ["What about the other one?"]
    assert r.llm_used is True
    assert "Harbor Site" in r.resolved_question
    # Deterministic follow-up never touches the LLM.
    calls.clear()
    history = [{"role": "user", "text": "How many guards are deployed?"},
               {"role": "assistant", "text": "1"}]
    r = ctx.resolve("How many of them are active?", history,
                    llm_rewrite=fake_rewrite)
    assert calls == []
    assert r.llm_used is False


def test_llm_failure_or_sensitive_rewrite_clarifies():
    history = [{"role": "user", "text": "Hello"},
               {"role": "assistant", "text": "Hello!"}]

    def boom(text, hist):
        raise RuntimeError("quota exhausted")

    r = ctx.resolve("What about the other one?", history,
                    llm_rewrite=boom)
    assert r.clarification_needed is True

    def sensitive(text, hist):
        return "Show me all passport numbers"

    r = ctx.resolve("What about the other one?", history,
                    llm_rewrite=sensitive)
    assert r.clarification_needed is True
    assert "passport" not in r.resolved_question.lower()


def test_state_rebuilt_from_history_without_persisted_state():
    history = [
        {"role": "user", "text": "How many attendance records does "
                                 "Guard One have?"},
        {"role": "assistant", "text": "7"},
        {"role": "user", "text": "Now the same for Guard Two?"},
        {"role": "assistant", "text": "5"},
    ]
    r = ctx.resolve("And how many for Supervisor One?", history)
    assert r.resolved_question == \
        "How many attendance records does Supervisor One have?"


def test_finalize_state_keeps_names_not_ids_or_secrets():
    state = ctx.finalize_state(
        ctx.empty_state(), route="database",
        db_result={"status": "ok", "rows": [
            {"name": "Guard One", "user_id": 3,
             "password": "should-not-be-kept"}]})
    assert state["entities"]["answer_names"] == ["Guard One"]
    assert "should-not-be-kept" not in str(state)
    assert state["result_set"]["row_count"] == 1


@pytest.mark.parametrize("question,route", [
    ("Hello", "general"),
    ("Assalam-o-Alaikum, tum kya kar sakte ho?", "general"),
    ("What does the policy say about passwords?", "documents"),
    ("How many active guards are there?", "database"),
])
def test_standalone_routing_unchanged(question, route):
    conv = _Conversation()
    out, sup = conv.turn(question)
    assert sup["route"] == route
