"""P6 claim-level grounding tests — synthetic chunks only, NO live
LLM calls (semantic scorer and LLM judge are injected fakes), no real
policy text anywhere in this file."""
from __future__ import annotations

import pytest

from app.core.config import get_settings
from app.rag import grounding
from app.rag.grounding import split_claims, verify_answer

LEAVE = {
    "doc_id": 11, "title": "Leave Rules (synthetic)", "section": "Annual",
    "page": 3, "rerank_score": 0.9,
    "text": ("Employees get 14 days of annual leave per year. "
             "Sick leave is 7 days per year. "
             "The rules take effect on 1 January 2027. "
             "Overtime is paid at 150 percent of the basic rate."),
}
RETIRE = {
    "doc_id": 12, "title": "Retirement (synthetic)", "section": "Age",
    "page": 5, "rerank_score": 0.8,
    "text": ("Employees retire at the age of 60 years. "
             "A farewell allowance of 5000 rupees is paid on retirement."),
}
CHUNKS = [LEAVE, RETIRE]
INSUFFICIENT = "INSUFFICIENT_EVIDENCE_TEXT"
DB_EVIDENCE = ["Result: deployed guards = 3.", "n: 3",
               "name: Guard One, site: North Gate"]


def ground(answer, chunks=CHUNKS, **kw):
    kw.setdefault("insufficient_text", INSUFFICIENT)
    return verify_answer(answer, chunks, **kw)


# ---------------------------------------------------------------------------
# Supported claims + per-claim citation mapping
# ---------------------------------------------------------------------------

def test_supported_claim_keeps_page_citation_mapped_per_claim():
    r = ground("Employees get 14 days of annual leave per year [1]. "
               "Employees retire at the age of 60 years [2].")
    assert r.supported_count == 2 and r.dropped_count == 0
    assert "[1]" in r.answer and "[2]" in r.answer
    by_idx = {c["citation_index"]: c for c in r.citations}
    assert by_idx[1]["page"] == 3 and by_idx[1]["doc_id"] == 11
    assert by_idx[1]["claim_indices"] == [1]
    assert by_idx[2]["page"] == 5 and by_idx[2]["claim_indices"] == [2]
    assert [c.citation_indices for c in r.claims] == [[1], [2]]


def test_wrong_citation_marker_is_remapped_to_supporting_chunk():
    r = ground("Employees get 14 days of annual leave [2].")
    assert r.claims[0].status == "supported"
    assert r.claims[0].citation_indices == [1]
    assert "citation_remapped" in r.claims[0].reasons
    assert r.citations[0]["page"] == 3


def test_multi_chunk_claim_cites_both_chunks():
    r = ground("Employees get 14 days annual leave and retire at 60 years.")
    assert r.claims[0].status == "supported"
    assert r.claims[0].citation_indices == [1, 2]


def test_paraphrase_with_synonyms_and_number_words_supported():
    r = ground("Staff are entitled to fourteen days of yearly leave [1].")
    assert r.claims[0].status == "supported"


def test_extractive_fallback_passage_passes_grounding():
    # The deterministic fallback draft is DB summary + first passage
    # (truncated); it must survive grounding with its citation added.
    draft = "Result: deployed guards = 3. " + LEAVE["text"][:200]
    r = ground(draft, db_evidence=DB_EVIDENCE)
    assert r.dropped_count == 0, [c.to_dict() for c in r.claims]
    assert "[1]" in r.answer
    assert "deployed guards = 3" in r.answer


# ---------------------------------------------------------------------------
# Unsupported claims: dropped + flagged, or insufficient evidence
# ---------------------------------------------------------------------------

def test_unsupported_claim_dropped_and_flagged_supported_kept():
    r = ground("Employees get 14 days of annual leave [1]. "
               "Managers receive a company helicopter every year.")
    assert r.supported_count == 1 and r.dropped_count == 1
    assert "helicopter" not in r.answer
    assert "could not be verified" in r.answer  # omission flagged
    assert r.citations and r.citations[0]["page"] == 3


def test_all_claims_unsupported_becomes_insufficient_evidence():
    r = ground("Managers receive a company helicopter every year.")
    assert r.all_unsupported
    assert r.answer == INSUFFICIENT
    assert r.citations == []


def test_claim_supported_only_by_filtered_out_chunk_is_dropped():
    # Permission filtering happens in retrieval; grounding only ever
    # sees the permitted chunks, so a fact from a chunk the caller may
    # not see cannot support a claim.
    r = ground("Employees retire at the age of 60 years [1].",
               chunks=[LEAVE])
    assert r.all_unsupported


def test_invented_entity_and_quoted_phrase_dropped():
    r = ground("Employees get 14 days of annual leave [1]. "
               "The Zebra Committee approved this in Lahore.")
    assert r.dropped_count == 1
    assert any("entity_mismatch" in reason
               for reason in r.claims[1].reasons)
    r2 = ground('The rules say "leave is unlimited for everyone" [1].')
    assert r2.all_unsupported


def test_negation_flip_dropped():
    r = ground("Employees are not entitled to annual leave [1].")
    assert r.all_unsupported


def test_heading_kept_only_with_a_supported_claim():
    r = ground("**Leave:**\nEmployees get 14 days of annual leave [1].\n"
               "**Perks:**\nManagers get a helicopter.")
    assert "**Leave:**" in r.answer
    assert "**Perks:**" not in r.answer
    assert "helicopter" not in r.answer


# ---------------------------------------------------------------------------
# Numbers and dates: exact after normalization
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("answer", [
    "Employees get 21 days of annual leave per year [1].",      # wrong value
    "Employees get 14 months of annual leave per year [1].",    # wrong unit
    "Sick leave is 14 days per year [1].",                      # swapped value
    "Overtime is paid at 200 percent of the basic rate [1].",   # wrong percent
])
def test_wrong_number_claims_dropped(answer):
    r = ground(answer)
    assert r.all_unsupported, r.claims[0].to_dict()
    assert any("number_mismatch" in reason or "contradicted" in reason
               for reason in r.claims[0].reasons)


@pytest.mark.parametrize("answer", [
    "Employees retire at sixty years [2].",
    "A farewell allowance of 5,000 rupees is paid on retirement [2].",
    "Overtime is paid at 150% of the basic rate [1].",
])
def test_normalized_number_forms_supported(answer):
    assert ground(answer).claims[0].status == "supported"


def test_lakh_multiplier_normalized():
    chunk = dict(RETIRE, text="The gratuity cap is 150000 rupees.")
    r = ground("The gratuity cap is 1.5 lakh rupees [1].", chunks=[chunk])
    assert r.claims[0].status == "supported"


@pytest.mark.parametrize("answer,ok", [
    ("The rules take effect on 1 January 2027 [1].", True),
    ("The rules take effect on January 1, 2027 [1].", True),
    ("The rules take effect on 01/01/2027 [1].", True),
    ("The rules take effect on 1 February 2027 [1].", False),
    ("The rules take effect on 01/02/2027 [1].", False),
    ("The rules take effect in January 2028 [1].", False),
])
def test_dates_must_match_exactly_after_normalization(answer, ok):
    r = ground(answer)
    assert (r.claims[0].status == "supported") is ok, r.claims[0].to_dict()


# ---------------------------------------------------------------------------
# Partial support
# ---------------------------------------------------------------------------

def test_partially_supported_sentence_keeps_supported_clause():
    r = ground("Employees get 14 days of annual leave, and managers "
               "receive a company car every year.")
    assert r.supported_count == 1 and r.dropped_count == 1
    assert "14 days of annual leave [1]" in r.answer
    assert "company car" not in r.answer


def test_bullets_and_table_rows_split_into_claims():
    segs = split_claims("- Annual leave is 14 days [1].\n"
                        "- Sick leave is 7 days [1].\n"
                        "| Item | Days |\n|---|---|\n| Annual | 14 |")
    claims = [s for s in segs if s.kind == "claim"]
    assert len(claims) == 4  # 2 bullets + header row + data row
    assert claims[0].prefix.startswith("-")


# ---------------------------------------------------------------------------
# Hybrid: database facts are not dropped
# ---------------------------------------------------------------------------

def test_hybrid_database_fact_kept_without_document_citation():
    r = ground("There are 3 deployed guards. "
               "Employees get 14 days of annual leave [1].",
               db_evidence=DB_EVIDENCE)
    assert r.supported_count == 2 and r.dropped_count == 0
    db_claim, doc_claim = r.claims
    assert db_claim.source == "database"
    assert db_claim.citation_indices == []
    assert doc_claim.citation_indices == [1]
    assert "3 deployed guards." in r.answer  # no [n] forced onto DB fact


def test_hybrid_wrong_database_number_dropped_document_kept():
    r = ground("There are 9 deployed guards. "
               "Employees get 14 days of annual leave [1].",
               db_evidence=DB_EVIDENCE)
    assert r.dropped_count == 1 and r.supported_count == 1
    assert "9 deployed" not in r.answer
    assert "14 days" in r.answer


def test_hybrid_all_document_claims_dropped_database_fact_survives():
    r = ground("There are 3 deployed guards. "
               "Managers receive a company helicopter.",
               db_evidence=DB_EVIDENCE)
    assert "3 deployed guards" in r.answer
    assert r.answer != INSUFFICIENT
    assert r.citations == []


# ---------------------------------------------------------------------------
# Answer language preserved (P2 normalization feeds verification)
# ---------------------------------------------------------------------------

def test_roman_urdu_answer_verified_and_language_preserved():
    r = ground("Mulazimeen ko saal mein 14 din salana chutti milti hai [1]. "
               "Managers ko helicopter milta hai.",
               language="roman_urdu")
    assert r.claims[0].status == "supported"
    assert "Mulazimeen ko saal mein 14 din" in r.answer
    assert "helicopter" not in r.answer
    assert "verify nahi ho sakein" in r.answer  # Roman Urdu flag


def test_urdu_script_answer_verified_and_language_preserved():
    r = ground("ملازمین کو سال میں 14 دن سالانہ چھٹی ملتی ہے [1]۔",
               language="urdu")
    assert r.claims[0].status == "supported"
    assert "ملازمین" in r.answer


# ---------------------------------------------------------------------------
# Semantic rescue + LLM judge (mocked; quota-safe discipline)
# ---------------------------------------------------------------------------

BORDERLINE = "Managers receive a company car every year."


def test_semantic_scorer_rescues_borderline_claim():
    calls = []

    def fake_scorer(claim, texts):
        calls.append((claim, len(texts)))
        return [0.9] * len(texts)

    r = ground(BORDERLINE, semantic_scorer=fake_scorer)
    assert r.claims[0].status == "supported"
    assert "semantic_support" in r.claims[0].reasons
    assert r.semantic_used and calls


def test_semantic_scorer_cannot_rescue_wrong_number():
    calls = []

    def fake_scorer(claim, texts):
        calls.append(claim)
        return [0.99] * len(texts)

    r = ground("Employees get 21 days of annual leave [1].",
               semantic_scorer=fake_scorer)
    assert r.all_unsupported
    assert calls == []  # hard gate fails first; scorer never consulted


def test_llm_judge_one_batched_call_for_low_confidence_only():
    payloads = []

    def fake_judge(payload):
        payloads.append(payload)
        return [{"supported": True, "citation_indices": [1]},
                {"supported": False}]

    r = ground("Employees get 14 days of annual leave [1]. "
               + BORDERLINE + " Directors receive a company boat yearly.",
               llm_judge=fake_judge)
    assert r.llm_judge_calls == 1
    assert len(payloads) == 1 and len(payloads[0]) == 2  # batched
    statuses = [c.status for c in r.claims]
    assert statuses == ["supported", "supported", "unsupported"]


def test_llm_judge_not_called_for_clear_claims():
    def fake_judge(payload):  # pragma: no cover - must not run
        raise AssertionError("judge called for a clear claim")

    r = ground("Employees get 14 days of annual leave [1].",
               llm_judge=fake_judge)
    assert r.llm_judge_calls == 0
    assert r.claims[0].status == "supported"


def test_llm_judge_failure_drops_borderline_claim():
    def failing_judge(payload):
        raise RuntimeError("quota exhausted")

    r = ground(BORDERLINE, llm_judge=failing_judge)
    assert r.all_unsupported
    assert r.llm_judge_calls == 1


def test_llm_judge_default_off_in_config():
    # Quota-safe: the judge must be opted into explicitly.
    assert get_settings().claim_grounding_llm_judge_enabled is False
    assert get_settings().claim_grounding_enabled is True


# ---------------------------------------------------------------------------
# Integration: workflow grounding node + RAG service (mocked LLM/retrieval)
# ---------------------------------------------------------------------------

def test_workflow_grounding_node_hybrid(monkeypatch):
    from app.workflows.graph import ChatWorkflow

    workflow = ChatWorkflow(gateway=object(), engine=object())
    monkeypatch.setattr(workflow.settings,
                        "claim_grounding_semantic_enabled", False)
    monkeypatch.setattr(workflow.settings,
                        "claim_grounding_llm_judge_enabled", False)
    state = {
        "route": "hybrid", "detected_language": "english",
        "final_answer": ("There are 3 deployed guards. Employees get "
                         "14 days of annual leave [1]. Managers receive "
                         "a company helicopter."),
        "sub_db_question": "How many guards are deployed?",
        "db_result": {"status": "ok", "summary": "Result: n = 3.",
                      "rows": [{"n": 3}], "columns": ["n"]},
        "doc_result": {"status": "evidence", "chunks": CHUNKS},
        "verification": {},
    }
    out = workflow.node_grounding(state)
    assert "3 deployed guards" in out["final_answer"]
    assert "14 days of annual leave [1]" in out["final_answer"]
    assert "helicopter" not in out["final_answer"]
    assert out["citations"][0]["page"] == 3
    claim_grounding = out["verification"]["claim_grounding"]
    assert claim_grounding["supported"] == 2
    assert claim_grounding["dropped"] == 1
    assert claim_grounding["llm_judge_calls"] == 0


def test_workflow_grounding_node_skips_database_route():
    from app.workflows.graph import ChatWorkflow

    workflow = ChatWorkflow(gateway=object(), engine=object())
    assert workflow.node_grounding(
        {"route": "database", "final_answer": "There are 3 guards.",
         "detected_language": "english"}) == {}


def test_rag_service_grounds_answer(monkeypatch):
    from app.llm.gateway import OpenRouterGateway
    from app.rag import service as rag_service

    monkeypatch.setattr(
        rag_service, "retrieve",
        lambda **kw: [dict(LEAVE, dense_score=0.9, rrf_score=1.0)])
    monkeypatch.setattr(
        OpenRouterGateway, "chat",
        lambda self, **kw: {"choices": [{"message": {"content":
            "Employees get 14 days of annual leave [1]. "
            "Managers receive a company helicopter."}}]})
    monkeypatch.setattr(grounding, "auto_semantic_scorer", lambda: None)
    result = rag_service.answer_question(
        query="annual leave?", user_id=1, role="admin")
    assert result["status"] == "answered"
    assert "helicopter" not in result["answer"]
    assert result["citations"][0]["page"] == 3
    assert result["grounding"]["dropped"] == 1


def test_rag_service_all_unsupported_becomes_insufficient(monkeypatch):
    from app.llm.gateway import OpenRouterGateway
    from app.rag import service as rag_service

    monkeypatch.setattr(
        rag_service, "retrieve",
        lambda **kw: [dict(LEAVE, dense_score=0.9, rrf_score=1.0)])
    monkeypatch.setattr(
        OpenRouterGateway, "chat",
        lambda self, **kw: {"choices": [{"message": {"content":
            "Employees get 99 days of annual leave [1]."}}]})
    monkeypatch.setattr(grounding, "auto_semantic_scorer", lambda: None)
    result = rag_service.answer_question(
        query="annual leave?", user_id=1, role="admin")
    assert result["status"] == "insufficient_evidence"
    assert result["answer"] is None
    assert result["citations"] == []


def test_workflow_respond_then_grounding_drops_invented_claim(monkeypatch):
    """Full respond -> grounding path with a mocked LLM draft: the
    invented sentence never reaches the final answer."""
    from app.workflows.graph import ChatWorkflow

    class FakeGateway:
        def chat(self, *, task, messages):
            return {"choices": [{"message": {"content":
                "Employees get 14 days of annual leave [1]. "
                "Managers receive a company helicopter."}}]}

    workflow = ChatWorkflow(gateway=FakeGateway(), engine=object())
    monkeypatch.setattr(workflow.settings,
                        "claim_grounding_semantic_enabled", False)
    monkeypatch.setattr(workflow.settings,
                        "claim_grounding_llm_judge_enabled", False)
    state = {
        "route": "documents", "detected_language": "english",
        "resolved_question": "How much annual leave do employees get?",
        "normalized_question": "How much annual leave do employees get?",
        "db_result": {},
        "doc_result": {"status": "evidence", "chunks": CHUNKS},
        "verification": {"allowed_numbers": ["1", "7", "14", "60",
                                             "150", "2027", "5000"]},
    }
    draft = workflow.node_respond(state)
    assert "helicopter" in draft["final_answer"]  # draft had it
    out = workflow.node_grounding({**state, **draft})
    assert "helicopter" not in out["final_answer"]
    assert "14 days of annual leave [1]" in out["final_answer"]
    assert out["citations"][0]["claim_indices"] == [1]
