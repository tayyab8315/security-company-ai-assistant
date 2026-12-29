"""LangGraph chat orchestration (spec §4, §8, §9 — Phase 5).

Graph: START -> context -> supervisor -> {database | document | hybrid |
general | clarify} -> verification -> respond -> persist -> END
(general/clarify skip verification/respond; they answer deterministically).

Reuse, not duplication: the database branch calls the Phase 3
TextToSQLEngine.ask(); the document branch calls the Phase 4 RAG
service's retrieve() (permission filtering stays inside Qdrant) and
builds grounded answers from those chunks only.

Numbers discipline (§4.7): the response node may only use numbers that
appear in verified evidence (DB rows / document chunks / the question).
A draft containing an unverified number is regenerated once, then
replaced by a deterministic summary — never shipped unverified.

Claim grounding (P6): document/hybrid drafts then pass a grounding
node that splits the answer into claims and verifies each against the
retrieved chunks (and, for hybrid, the verified database facts, which
are never dropped for lacking a document citation). Unsupported
claims are dropped and flagged; supported claims keep page citations
mapped per claim. See app/rag/grounding.py.
"""
from __future__ import annotations

import json
import re
import uuid
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from app.core.config import get_settings
from app.core.errors import AppError
from app.core.logging import get_logger
from app.database.models import Role
from app import normalization as norm
from app.llm.gateway import OpenRouterGateway
from app.rag import grounding
from app.rag import service as rag_service
from app.text_to_sql.engine import TextToSQLEngine
from app.workflows import context_resolver as ctxres
from app.workflows import language as lang
from app.workflows.memory import get_checkpointer, thread_id_for

log = get_logger("workflows.graph")


class ChatState(TypedDict, total=False):
    request_id: str
    conversation_id: int
    user_id: int
    user_email: str
    role: str
    business_user_id: int | None
    raw_question: str
    detected_language: str  # answer language: english|roman_urdu|urdu
    resolved_question: str
    normalized_question: str  # canonical English form (P2)
    normalization: dict
    is_follow_up: bool
    route: str  # database|documents|hybrid|general|clarification|spreadsheet
    denial: bool
    sub_db_question: str
    sub_doc_question: str
    doc_query: str  # retrieval query actually used (English expansion for RU/Urdu)
    db_result: dict
    doc_result: dict
    history: list[dict]
    conversation_state: dict  # P4 resolver state (per conversation)
    context_resolution: dict  # P4 resolution audit metadata
    route_hint: str
    clarification_question: str
    context_summary: str
    verification: dict
    retry_count: int
    final_answer: str
    citations: list[dict]
    data: list[dict]
    usage: dict


# ---------------------------------------------------------------------------
# Deterministic texts (per language)
# ---------------------------------------------------------------------------
T = {
    "insufficient": {
        "english": "I could not find enough evidence in the company documents to answer that. Please rephrase or ask about a specific policy.",
        "roman_urdu": "Company documents mein is sawal ka kaafi saboot nahi mila. Meherbani karke sawal dobara likhein ya kisi khaas policy ke baray mein poochein.",
        "urdu": "کمپنی دستاویزات میں اس سوال کا کافی ثبوت نہیں ملا۔ براہ کرم سوال دوبارہ لکھیں یا کسی خاص پالیسی کے بارے میں پوچھیں۔",
    },
    "clarification": {
        "english": "Could you clarify what you would like to know? I can answer questions about company data (guards, sites, attendance, leave) or about company policy documents.",
        "roman_urdu": "Zara wazahat kar dein ke aap kya janna chahte hain? Main company data (guards, sites, attendance, leave) ya company policy documents ke baray mein jawab de sakta hun.",
        "urdu": "براہ کرم وضاحت کریں کہ آپ کیا جاننا چاہتے ہیں؟ میں کمپنی ڈیٹا (گارڈز، سائٹس، حاضری، چھٹی) یا کمپنی پالیسی دستاویزات کے بارے میں جواب دے سکتا ہوں۔",
    },
    "denial": {
        "english": "I cannot provide passwords, tokens, passport numbers or other credentials/secrets. That information is blocked for every role, including administrators.",
        "roman_urdu": "Main passwords, tokens, passport numbers ya doosri khufiya maloomat nahi de sakta. Ye maloomat har role ke liye blocked hain, administrator ke liye bhi.",
        "urdu": "میں پاس ورڈز، ٹوکنز، پاسپورٹ نمبرز یا دیگر خفیہ معلومات نہیں دے سکتا۔ یہ معلومات ہر رول کے لیے مسدود ہیں، منتظم کے لیے بھی۔",
    },
    "general": {
        "english": "Hello! I am the security company assistant. I can answer questions about company data — for example how many guards are deployed, site and attendance details, leave balances — and about company policy documents (gratuity, retirement, gate passes, separation and more), in English, Urdu or Roman Urdu. Just ask.",
        "roman_urdu": "Assalam-o-Alaikum! Main security company ka assistant hun. Main company data ke baray mein jawab de sakta hun — masalan kitne guards deployed hain, sites aur attendance ki tafseel, leave balances — aur company policy documents (gratuity, retirement, gate passes, separation waghera) ke baray mein bhi, English, Urdu ya Roman Urdu mein. Bas pooch lein.",
        "urdu": "السلام علیکم! میں سیکیورٹی کمپنی کا اسسٹنٹ ہوں۔ میں کمپنی ڈیٹا کے بارے میں جواب دے سکتا ہوں — مثلاً کتنے گارڈز تعینات ہیں، سائٹس اور حاضری کی تفصیل، چھٹیوں کا بیلنس — اور کمپنی پالیسی دستاویزات کے بارے میں بھی۔ بس پوچھ لیں۔",
    },
    "spreadsheet": {
        "english": "Spreadsheet analysis needs the file itself: please use the spreadsheet analysis endpoint (POST /api/analysis/spreadsheet) with your CSV/XLSX file and a structured operation. I do not calculate from files described in chat.",
        "roman_urdu": "Spreadsheet analysis ke liye file chahiye hoti hai: meherbani karke spreadsheet analysis endpoint (POST /api/analysis/spreadsheet) par apni CSV/XLSX file bhejein. Main chat mein batayi gayi file par calculation nahi karta.",
        "urdu": "اسپریڈشیٹ تجزیے کے لیے فائل درکار ہوتی ہے: براہ کرم اسپریڈشیٹ تجزیہ اینڈ پوائنٹ (POST /api/analysis/spreadsheet) پر اپنی CSV/XLSX فائل بھیجیں۔",
    },
}


def _text(key: str, language: str) -> str:
    return T[key].get(language) or T[key]["english"]


# ---------------------------------------------------------------------------
# Routing (deterministic first; one LLM call only when rules are silent)
# ---------------------------------------------------------------------------
_DB_STRONG = ("how many", "count", "list", "show me", "total", "kitne", "kitna")
_DB_CUES = _DB_STRONG + (
    "deployed", "deploy", "guard", "employees", "employee", "sites", "site",
    "attendance", "leave balance", "salary of", "invoice", "customer",
    "shift", "names of", "mulazim", "bande", "banday",
)
_DOC_CUES = (
    "policy", "policies", "document", "documents", "procedure", "guideline",
    "rules", "rule", "handbook", "manual", "says about", "say about",
    "gratuity", "retirement", "gate pass", "final settlement", "separation",
    "annual leave", "sick leave", "entitlement", "eligible", "eligibility",
    # Named document types/topics that carry no "policy" word — without
    # these, "Who approves hiring for a security guard, per the hiring
    # authority matrix?" scored only the DB cue "guard" and misrouted to
    # database (observed 2026-12-28/29).
    "matrix", "authority matrix", "hiring authority", "approval matrix",
    "mobile phone", "capability building", "salary disbursement", "circular",
    "standard operating",
)
# Explicit reference to a named document: "per the hiring authority
# matrix", "according to the retirement policy", "as per the manual".
# Such a reference is document intent even when the question also mentions
# guards/employees (DB cues); only a strong count/list question stays
# database/hybrid via the scoring below.
_DOC_REFERENCE = re.compile(
    r"\b(?:per|according to|as per|under|from)\s+"
    r"(?:the\s+|our\s+|company\s+)?"
    r"(?:[\w-]+\s+){0,3}"
    r"(?:matrix|policy|policies|manual|handbook|guidelines?|procedures?|"
    r"documents?|circular|sop)\b"
)
_GREETING = {
    "hello", "hi", "hey", "salam", "salaam", "aoa", "assalam", "alaikum",
    "walaikum", "shukriya", "thanks", "thank",
}
_CAPABILITY = (
    "what can you do", "tum kya kar sakte", "aap kya kar sakte",
    "kya kar sakte ho", "your capabilities", "who are you", "tum kaun ho",
    "tum kon ho", "help me", "madad karo",
)


def _score(low: str, cues) -> int:
    return sum(1 for c in cues if c in low)


class ChatWorkflow:
    """The compiled LangGraph chat graph plus its node implementations."""

    def __init__(self, gateway: OpenRouterGateway | None = None,
                 engine: TextToSQLEngine | None = None) -> None:
        self.gateway = gateway or OpenRouterGateway()
        self.engine = engine or TextToSQLEngine(gateway=self.gateway)
        self.settings = get_settings()
        self._graph = None
        self._llm_calls = 0

    # -- LLM helper (counts workflow-level calls; engine counts its own) --
    def _llm_text(self, *, task: str, system: str, user: str) -> str:
        body = self.gateway.chat(
            task=task,
            messages=[{"role": "system", "content": system},
                      {"role": "user", "content": user}],
        )
        self._llm_calls += 1
        return body["choices"][0]["message"]["content"].strip()

    # ------------------------------------------------------------------
    # Node: context understanding (§4.2)
    # ------------------------------------------------------------------
    def node_context(self, state: ChatState) -> dict:
        raw = state["raw_question"].strip()
        # P2: normalize BEFORE routing/SQL/RAG. Deterministic first; one
        # LLM translation only when deterministic confidence is low on
        # non-English input (quota-safe). Original preserved in state.
        det = norm.normalize_query(raw)
        language = det.answer_language
        history = state.get("history") or []

        # P4: intelligent conversational context resolver. Deterministic
        # entity/filter/period/result-set resolution over this
        # conversation's tracked state; the LLM rewrite below is called
        # ONLY when deterministic resolution is low-confidence.
        def _rewrite(text: str, hist: list[dict]) -> str:
            hist_text = "\n".join(
                f"{m['role']}: {m['text']}" for m in hist)
            return self._llm_text(
                task="routing",
                system=("Rewrite the user's follow-up message into ONE "
                        "standalone question that keeps the conversation's "
                        "subject, entities and filters, replacing any "
                        "filter the user changed. Output ONLY the question."),
                user=f"Conversation so far:\n{hist_text}\n\nFollow-up: {text}",
            )

        try:
            resolution = ctxres.resolve(
                raw, history,
                prior_state=state.get("conversation_state") or None,
                llm_rewrite=_rewrite)
        except AppError:
            resolution = ctxres.resolve(
                raw, history,
                prior_state=state.get("conversation_state") or None)
        resolved = resolution.resolved_question

        if resolution.is_follow_up or resolution.clarification_needed \
                or resolved != raw:
            # Normalized form follows the RESOLVED question; the answer
            # language still follows the user's original message.
            normalized = norm.normalize_query(resolved)
            normalized.answer_language = language
            normalized.original = raw
        elif det.needs_llm:
            def _translate(text: str) -> str:
                return self._llm_text(
                    task="routing",
                    system=("Translate the user's question into English. "
                            "Preserve names, numbers and dates exactly. "
                            "Output ONLY the translation."),
                    user=text,
                )
            try:
                normalized = norm.normalize_query(raw, llm_translate=_translate)
            except AppError:
                normalized = det
        else:
            normalized = det
        return {
            "detected_language": language,
            "is_follow_up": resolution.is_follow_up,
            "resolved_question": resolved,
            "normalized_question": normalized.normalized,
            "normalization": normalized.to_dict(),
            "conversation_state": resolution.state,
            "context_resolution": resolution.to_dict(),
            "route_hint": resolution.route_hint or "",
            "clarification_question":
                resolution.clarification_question or "",
            "db_result": {}, "doc_result": {}, "final_answer": "",
            "citations": [], "data": [], "retry_count": 0,
            "verification": {}, "denial": False,
            "route": "clarification" if resolution.clarification_needed
                     else "",
            "sub_db_question": resolution.sub_db_question,
            "sub_doc_question": resolution.sub_doc_question,
            "doc_query": "",
        }

    # ------------------------------------------------------------------
    # Node: supervisor (§4.1)
    # ------------------------------------------------------------------
    def node_supervisor(self, state: ChatState) -> dict:
        resolved = state["resolved_question"]
        normalized_q = state.get("normalized_question") or resolved
        low = " " + resolved.lower() + " "
        nlow = " " + normalized_q.lower() + " "
        language = state["detected_language"]

        # Sensitive-data demand: never routed to a data workflow. Checked
        # on original + resolved + normalized (P2) so asking in Urdu /
        # Roman Urdu / mixed script cannot bypass the gate; a policy
        # question ABOUT the topic still routes to documents.
        if norm.is_sensitive_demand(state.get("raw_question") or "",
                                    resolved, normalized_q) \
                and "polic" not in low and "polic" not in nlow:
            return {"route": "clarification", "denial": True,
                    "final_answer": _text("denial", language)}

        # P4: clarification only when the resolver found the reference
        # truly unresolvable/ambiguous (checked after the sensitive
        # gate so a sensitive demand is denied, not clarified).
        if state.get("route") == "clarification":
            return {"route": "clarification",
                    "final_answer": state.get("clarification_question")
                    or _text("clarification", language)}

        tokens = set(re.findall(r"[a-z']+", low + nlow))
        if (tokens & _GREETING
                or any(c in low or c in nlow for c in _CAPABILITY)) \
                and _score(low + nlow, _DB_CUES) == 0 \
                and _score(low + nlow, _DOC_CUES) == 0:
            return {"route": "general"}

        if any(w in low + nlow for w in ("spreadsheet", "excel", "csv")) and \
                any(w in low + nlow for w in ("upload", "file", "analy", "calculate")):
            return {"route": "spreadsheet"}

        # P4 route hint: hybrid split, document follow-up/topic switch,
        # database follow-up, countable-record subjects ("vehicle
        # documents"). Trusted at deterministic confidence; explicit
        # document references still win over a database hint below.
        hint = state.get("route_hint") or ""
        hint_conf = (state.get("context_resolution") or {}).get(
            "confidence", 0)
        if hint == "hybrid" and hint_conf >= 0.7:
            return {"route": "hybrid",
                    "sub_db_question": state.get("sub_db_question")
                    or resolved,
                    "sub_doc_question": state.get("sub_doc_question")
                    or resolved}
        if hint == "documents" and hint_conf >= 0.7:
            return {"route": "documents"}
        if hint == "database" and hint_conf >= 0.7 \
                and not _DOC_REFERENCE.search(low + nlow):
            return {"route": "database"}

        # Score on the resolved question AND its normalized English form
        # (P2: Urdu/Roman-Urdu/mixed text hides English router cues).
        texts = [low, nlow]
        db_score = max(_score(t, _DB_CUES) for t in texts)
        doc_score = max(_score(t, _DOC_CUES) for t in texts)
        db_strong = any(s in t for t in texts for s in _DB_STRONG)
        compound = ("," in resolved) or (" and " in low) or (" aur " in low) \
            or (" and " in nlow)
        doc_reference = any(_DOC_REFERENCE.search(t) for t in texts)

        if doc_reference and not db_strong:
            return {"route": "documents"}
        if doc_reference:
            # Strong count/list + explicit document reference: let the
            # reference outweigh incidental DB cues in the scoring below
            # (compound questions still become hybrid first).
            doc_score += 2

        if db_strong and doc_score > 0 and compound:
            m = re.split(r",?\s+and\s+what\s+does\s+", resolved, flags=re.I)
            if len(m) == 2:
                return {"route": "hybrid", "sub_db_question": m[0].strip(),
                        "sub_doc_question": "What does " + m[1].strip()}
            return {"route": "hybrid", "sub_db_question": resolved,
                    "sub_doc_question": resolved}
        if doc_score > 0 and doc_score >= db_score:
            return {"route": "documents"}
        if db_score > 0 and db_score > doc_score:
            return {"route": "database"}
        if db_score > 0 and doc_score == 0:
            return {"route": "database"}

        # Rules silent: ONE LLM classification call; failure -> clarify.
        try:
            out = self._llm_text(
                task="routing",
                system=("Classify the question into exactly one label: "
                        "database (facts/counts/lists from company records), "
                        "documents (company policy/documents), hybrid (both), "
                        "general (greeting/smalltalk), clarification (too "
                        "ambiguous to act on). Output ONLY the label."),
                user=normalized_q,
            )
            label = out.strip().lower()
            if label in ("database", "documents", "hybrid", "general", "clarification"):
                return {"route": label}
        except AppError:
            pass
        return {"route": "clarification",
                "final_answer": _text("clarification", language)}

    # ------------------------------------------------------------------
    # Branch helpers
    # ------------------------------------------------------------------
    def _run_database(self, state: ChatState, question: str) -> dict:
        outcome = self.engine.ask(
            question,
            role=Role(state["role"]),
            business_user_id=state.get("business_user_id"),
        )
        rows = [_jsonable(r) for r in outcome.rows]
        return {
            "status": outcome.status,
            "summary": outcome.summary,
            "rows": rows,
            "columns": outcome.columns,
            "verification": outcome.verification,
            "error": outcome.error,
            "sql_hash": outcome.sql_hash,
            "usage": outcome.usage,
        }

    def _doc_query_for(self, state: ChatState, question: str) -> str:
        """Retrieval query: the normalized English form (P2) — this is
        the fix for the Phase 4 transliteration miss, now unified for
        Urdu script, Roman Urdu and mixed questions. One LLM translation
        only when deterministic normalization confidence is low."""
        if question == state.get("resolved_question") \
                and state.get("normalized_question"):
            info = state.get("normalization") or {}
            if not info.get("needs_llm"):
                return state["normalized_question"]
        det = norm.normalize_query(question)
        if det.language == "english" or not det.needs_llm:
            return det.normalized
        try:
            out = self._llm_text(
                task="routing",
                system=("Translate the user's question into English for "
                        "document search. Preserve names and numbers. "
                        "Output ONLY the translation."),
                user=question,
            )
            return out or det.normalized
        except AppError:
            return det.normalized

    def _run_documents(self, state: ChatState, question: str) -> dict:
        query = self._doc_query_for(state, question)
        results = rag_service.retrieve(
            query=query, user_id=state["user_id"], role=state["role"]
        )
        if not results:
            return {"status": "insufficient_evidence", "chunks": [], "query_used": query}
        best_dense = max((r.get("dense_score") or 0.0) for r in results)
        if best_dense < self.settings.rag_min_dense_score:
            return {"status": "insufficient_evidence", "chunks": results,
                    "query_used": query}
        return {"status": "evidence", "chunks": results, "query_used": query}

    # ------------------------------------------------------------------
    # Nodes: branches
    # ------------------------------------------------------------------
    def node_database(self, state: ChatState) -> dict:
        question = state.get("normalized_question") or state["resolved_question"]
        return {"db_result": self._run_database(state, question)}

    def node_document(self, state: ChatState) -> dict:
        res = self._run_documents(state, state["resolved_question"])
        return {"doc_result": res, "doc_query": res.get("query_used", "")}

    def node_hybrid(self, state: ChatState) -> dict:
        sub_db = state.get("sub_db_question") or state["resolved_question"]
        db = self._run_database(
            state, norm.normalize_query(sub_db).normalized)
        doc = self._run_documents(state, state.get("sub_doc_question") or state["resolved_question"])
        return {"db_result": db, "doc_result": doc, "doc_query": doc.get("query_used", "")}

    def node_general(self, state: ChatState) -> dict:
        key = "spreadsheet" if state.get("route") == "spreadsheet" else "general"
        return {"final_answer": _text(key, state["detected_language"])}

    def node_clarify(self, state: ChatState) -> dict:
        if not state.get("final_answer"):
            return {"final_answer": _text("clarification", state["detected_language"])}
        return {}

    # ------------------------------------------------------------------
    # Node: verification (§4.7) — build the locked evidence set
    # ------------------------------------------------------------------
    def node_verification(self, state: ChatState) -> dict:
        allowed: set[str] = set(_numbers_in(state["resolved_question"]))
        allowed |= _numbers_in(state.get("raw_question") or "")
        allowed |= _numbers_in(state.get("normalized_question") or "")
        notes: list[str] = []
        db = state.get("db_result") or {}
        doc = state.get("doc_result") or {}
        data: list[dict] = []
        if db:
            if db.get("status") == "ok":
                data = db.get("rows") or []
                allowed |= _numbers_in(json.dumps(data, default=str))
                allowed |= _numbers_in(db.get("summary") or "")
                allowed.add(str(len(data)))
                notes.append(f"database: ok, {len(data)} row(s), "
                             f"engine-verified={bool((db.get('verification') or {}).get('verified'))}")
            else:
                notes.append(f"database: {db.get('status')}")
        if doc:
            if doc.get("status") == "evidence":
                for ch in doc.get("chunks") or []:
                    allowed |= _numbers_in(ch.get("text") or "")
                notes.append(f"documents: evidence, {len(doc.get('chunks') or [])} chunk(s)")
            else:
                notes.append("documents: insufficient evidence")
        return {
            "verification": {
                "allowed_numbers": sorted(allowed),
                "notes": notes,
                "db_status": db.get("status"),
                "doc_status": doc.get("status"),
            },
            "data": data,
        }

    # ------------------------------------------------------------------
    # Node: response generation (§4.8)
    # ------------------------------------------------------------------
    def node_respond(self, state: ChatState) -> dict:
        language = state["detected_language"]
        route = state["route"]
        db = state.get("db_result") or {}
        doc = state.get("doc_result") or {}

        # Deterministic endings for non-ok branches (no LLM numbers).
        if route == "database" and db.get("status") != "ok":
            msg = db.get("summary") or db.get("error") or "The query could not be completed."
            return {"final_answer": msg}
        if route == "documents" and doc.get("status") != "evidence":
            return {"final_answer": _text("insufficient", language)}
        if route == "hybrid" and db.get("status") != "ok" and doc.get("status") != "evidence":
            return {"final_answer": _text("insufficient", language)}

        facts: list[str] = []
        if db.get("status") == "ok":
            facts.append("DATABASE FACTS (verified, from company records): "
                         + (db.get("summary") or "")
                         + "\nRows: " + json.dumps(db.get("rows") or [], default=str)[:2500])
        elif route == "hybrid" and db:
            facts.append("DATABASE: no result (" + str(db.get("status")) + ").")
        chunks = (doc.get("chunks") or []) if doc.get("status") == "evidence" else []
        if chunks:
            passages = "\n\n".join(
                f"[{i}] (Document: {c['title']}; Page: {c.get('page') if c.get('page') is not None else '-'})\n{c['text']}"
                for i, c in enumerate(chunks, start=1)
            )
            facts.append("DOCUMENT PASSAGES (cite with [n]):\n" + passages)
        elif route == "hybrid" and doc:
            facts.append("DOCUMENTS: insufficient evidence in the documents for this part.")

        lang_name = {"english": "English",
                     "roman_urdu": "Roman Urdu (Urdu written in Latin letters)",
                     "urdu": "Urdu script"}[language]
        system = (
            f"Write the final answer in {lang_name}. Use ONLY the verified "
            "facts provided. NEVER introduce a number that is not in the "
            "facts. Keep figures exactly as given. When facts come from "
            "both the database and documents, present the two parts "
            "clearly separated and labelled. Cite document passages with "
            "their [n] markers, at the end of each sentence that uses "
            "document facts. Be concise and natural."
        )
        user = f"Question: {state['resolved_question']}"
        normalized_q = state.get("normalized_question") or ""
        if normalized_q and normalized_q != state["resolved_question"]:
            user += f"\nNormalized question (English): {normalized_q}"
        user += "\n\n" + "\n\n".join(facts)
        allowed = set((state.get("verification") or {}).get("allowed_numbers") or [])

        draft: str | None = None
        for attempt in range(2):
            try:
                text = self._llm_text(task="response", system=system, user=user)
            except AppError:
                break
            extra = _numbers_in(text) - allowed
            if not extra:
                draft = text
                break
            user += (f"\n\nYour previous draft used unverified numbers: "
                     f"{sorted(extra)}. Rewrite using ONLY the numbers in the facts.")
        if draft is None:
            # Deterministic fallback: verified summary + first passage.
            parts = []
            if db.get("status") == "ok":
                parts.append(db.get("summary") or "")
            if chunks:
                parts.append(chunks[0]["text"][:400])
            draft = " ".join(p for p in parts if p) or _text("insufficient", language)

        citations: list[dict] = []
        if chunks:
            cited = sorted({int(m) for m in re.findall(r"\[(\d+)\]", draft)
                            if 1 <= int(m) <= len(chunks)})
            if not cited:
                cited = list(range(1, min(len(chunks), 3) + 1))
            citations = [
                {"document_title": chunks[i - 1]["title"],
                 "section": chunks[i - 1].get("section"),
                 "page": chunks[i - 1].get("page"),
                 "doc_id": chunks[i - 1]["doc_id"]}
                for i in cited
            ]
        verification = dict(state.get("verification") or {})
        verification["answer_numbers_checked"] = True
        verification["draft_accepted"] = draft is not None
        return {"final_answer": draft, "citations": citations,
                "verification": verification}

    # ------------------------------------------------------------------
    # Node: claim-level grounding (P6) — document/hybrid drafts only
    # ------------------------------------------------------------------
    def node_grounding(self, state: ChatState) -> dict:
        route = state.get("route")
        if route not in ("documents", "hybrid") \
                or not self.settings.claim_grounding_enabled:
            return {}
        draft = state.get("final_answer") or ""
        if not draft:
            return {}
        db = state.get("db_result") or {}
        doc = state.get("doc_result") or {}
        chunks = (doc.get("chunks") or []) \
            if doc.get("status") == "evidence" else []
        db_evidence: list[str] = []
        if db.get("status") == "ok":
            # Verified database facts: summary + rows rendered as
            # key: value lines, so hybrid DB claims verify against
            # them and are never dropped for lacking a citation.
            if db.get("summary"):
                db_evidence.append(db["summary"])
            for row in db.get("rows") or []:
                db_evidence.append(
                    ", ".join(f"{k}: {v}" for k, v in row.items()))
            if db.get("columns"):
                db_evidence.append(
                    "Columns: " + ", ".join(db["columns"]))
        if not chunks and not db_evidence:
            return {}  # deterministic insufficient-evidence answer
        judge = None
        if self.settings.claim_grounding_llm_judge_enabled:
            judge = grounding.make_llm_judge(
                lambda system, user: self._llm_text(
                    task="verification", system=system, user=user))
        result = grounding.verify_answer(
            draft, chunks,
            db_evidence=db_evidence or None,
            # The database sub-question supplies the subject words a
            # hybrid claim restates ("deployed guards") next to the
            # result value; numbers still verify against rows only.
            db_context=norm.normalize_query(
                state.get("sub_db_question")
                or state.get("resolved_question") or "").normalized,
            language=state["detected_language"],
            insufficient_text=_text("insufficient",
                                    state["detected_language"]),
            semantic_scorer=("auto" if self.settings
                             .claim_grounding_semantic_enabled else None),
            llm_judge=judge,
            config=grounding.GroundingConfig(
                min_coverage=self.settings.claim_grounding_min_coverage),
        )
        answer = result.answer
        citations = result.citations
        if result.all_unsupported and db.get("status") == "ok" \
                and db.get("summary"):
            # Never lose a verified database fact because the draft's
            # phrasing failed grounding: fall back to the summary.
            answer = db["summary"]
            citations = []
        verification = dict(state.get("verification") or {})
        verification["claim_grounding"] = result.to_dict()
        return {"final_answer": answer, "citations": citations,
                "verification": verification}

    # ------------------------------------------------------------------
    # Node: persist turn into graph state (checkpointed)
    # ------------------------------------------------------------------
    def node_persist(self, state: ChatState) -> dict:
        history = list(state.get("history") or [])
        history.append({"role": "user", "text": state["raw_question"]})
        history.append({"role": "assistant", "text": state.get("final_answer") or ""})
        summary_bits = [f"route={state.get('route')}"]
        db = state.get("db_result") or {}
        if db.get("summary"):
            summary_bits.append(f"db: {db['summary']}")
        doc = state.get("doc_result") or {}
        if doc.get("status"):
            summary_bits.append(f"docs: {doc['status']}")
        return {
            "history": history[-16:],
            "context_summary": "; ".join(summary_bits),
            "conversation_state": ctxres.finalize_state(
                state.get("conversation_state") or {},
                route=state.get("route"),
                db_result=db, doc_result=doc),
        }

    # ------------------------------------------------------------------
    # Graph assembly + service entry point
    # ------------------------------------------------------------------
    def graph(self):
        if self._graph is None:
            builder = StateGraph(ChatState)
            builder.add_node("context", self.node_context)
            builder.add_node("supervisor", self.node_supervisor)
            builder.add_node("database", self.node_database)
            builder.add_node("document", self.node_document)
            builder.add_node("hybrid", self.node_hybrid)
            builder.add_node("general", self.node_general)
            builder.add_node("clarify", self.node_clarify)
            builder.add_node("verification", self.node_verification)
            builder.add_node("respond", self.node_respond)
            builder.add_node("grounding", self.node_grounding)
            builder.add_node("persist", self.node_persist)
            builder.add_edge(START, "context")
            builder.add_edge("context", "supervisor")
            builder.add_conditional_edges(
                "supervisor",
                lambda s: s.get("route") or "clarification",
                {"database": "database", "documents": "document",
                 "hybrid": "hybrid", "general": "general",
                 "spreadsheet": "general", "clarification": "clarify"},
            )
            for branch in ("database", "document", "hybrid"):
                builder.add_edge(branch, "verification")
            builder.add_edge("verification", "respond")
            builder.add_edge("respond", "grounding")
            builder.add_edge("grounding", "persist")
            builder.add_edge("general", "persist")
            builder.add_edge("clarify", "persist")
            builder.add_edge("persist", END)
            self._graph = builder.compile(checkpointer=get_checkpointer())
        return self._graph

    def chat(self, *, user_id: int, user_email: str, role: str,
             business_user_id: int | None, conversation_id: int,
             message: str) -> dict:
        self._llm_calls = 0
        initial: ChatState = {
            "request_id": uuid.uuid4().hex,
            "conversation_id": conversation_id,
            "user_id": user_id,
            "user_email": user_email,
            "role": role,
            "business_user_id": business_user_id,
            "raw_question": message,
        }
        result = self.graph().invoke(
            initial, {"configurable": {"thread_id": thread_id_for(conversation_id)}}
        )
        db_usage = ((result.get("db_result") or {}).get("usage") or {})
        return {
            "conversation_id": conversation_id,
            "answer": result.get("final_answer") or "",
            "route": result.get("route") or "clarification",
            "language": result.get("detected_language") or "english",
            "resolved_question": result.get("resolved_question"),
            "original_question": message,
            "normalized_question": result.get("normalized_question"),
            "normalization": result.get("normalization") or {},
            "context_resolution": result.get("context_resolution") or {},
            "citations": result.get("citations") or [],
            "data": result.get("data") or [],
            "verification": result.get("verification") or {},
            "usage": {
                "workflow_llm_calls": self._llm_calls,
                "engine_llm_calls": db_usage.get("llm_calls", 0),
                "claim_grounding_llm_calls": (
                    (result.get("verification") or {})
                    .get("claim_grounding") or {}).get(
                        "llm_judge_calls", 0),
            },
        }


_NUM = re.compile(r"\d[\d,]*(?:\.\d+)?")


def _numbers_in(text: str) -> set[str]:
    out = set()
    for m in _NUM.findall(text or ""):
        v = m.replace(",", "")
        if "." in v:
            v = v.rstrip("0").rstrip(".")
        out.add(v)
        if v.endswith(".0"):
            out.add(v[:-2])
    return out


def _jsonable(row: dict) -> dict:
    out = {}
    for k, v in row.items():
        if v is None or isinstance(v, (str, int, float, bool)):
            out[k] = v
        else:
            out[k] = str(v)
    return out


# Shared instance used by the API layer.
_workflow: ChatWorkflow | None = None


def get_workflow() -> ChatWorkflow:
    global _workflow
    if _workflow is None:
        _workflow = ChatWorkflow()
    return _workflow
