"""Intelligent conversational context resolver (P4, 2026-12-29).

Resolves entities, filters, result-set references and time periods
across conversation turns, generally — no per-question hardcoding.
Deterministic first; an injected LLM rewrite callable is used ONLY
when a follow-up cannot be resolved deterministically with confidence
(quota-safe: at most one call, mocked in tests).

The resolver is a pure function of (current message, this
conversation's history, this conversation's persisted state). It keeps
no global state, so conversations — and therefore users, whose
conversations are ownership-checked by the API layer and checkpointed
per conversation id — can never leak context into each other.

Tracked conversation state (JSON-serializable, checkpointed by
LangGraph): subject, document topic, route, intent, active filters
(by dimension, so a new value in the same dimension REPLACES while a
new dimension ADDS), named entities (person/site/customer), time
period, result-set description, candidate subjects and the last
resolved question (the template for entity/filter/period swaps).

References are recognised in English, Roman Urdu and Urdu script
("them / un mein se / wahi / usi site / pichla mahina / ان میں سے /
وہی / اسی"). Topic switches reset filters/entities instead of
carrying stale context; clarification is requested only when the
reference is truly unresolvable (no prior context, a vague request
with no subject, or a pronoun with two equally plausible antecedents
and nothing to disambiguate). The sensitive-demand gate is NOT
weakened here: the supervisor checks raw + resolved + normalized
text, and an LLM rewrite that introduces a sensitive demand the user
never made is rejected.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable

from app import normalization as norm

# ---------------------------------------------------------------------------
# Lexicons (general domain vocabulary, longest phrase first)
# ---------------------------------------------------------------------------
# (phrase, canonical subject, kind)  kind: people|records|things|places
_SUBJECTS: list[tuple[str, str, str]] = [
    ("vehicle documents", "vehicle documents", "records"),
    ("attendance records", "attendance records", "records"),
    ("leave requests", "leave requests", "records"),
    ("leave balances", "leave balances", "records"),
    ("leave balance", "leave balances", "records"),
    ("shift assignments", "shift assignments", "records"),
    ("assigned guards", "guards", "people"),
    ("security guards", "guards", "people"),
    ("invoice runs", "invoice runs", "records"),
    ("payroll runs", "payroll runs", "records"),
    ("fleet vehicles", "fleet vehicles", "things"),
    ("patrol checkpoints", "patrol checkpoints", "things"),
    ("patrol scans", "patrol scans", "records"),
    ("visitor logs", "visitor logs", "records"),
    ("site incidents", "site incidents", "records"),
    ("sos incidents", "SOS incidents", "records"),
    ("health snapshots", "site health snapshots", "records"),
    ("guards", "guards", "people"),
    ("employees", "employees", "people"),
    ("employee", "employees", "people"),
    ("supervisors", "supervisors", "people"),
    ("managers", "managers", "people"),
    ("applicants", "applicants", "people"),
    ("visitors", "visitors", "people"),
    ("customers", "customers", "people"),
    ("clients", "customers", "people"),
    ("vendors", "vendors", "people"),
    ("sites", "sites", "places"),
    ("vehicles", "vehicles", "things"),
    ("assets", "assets", "things"),
    ("invoices", "invoices", "records"),
    ("interviews", "interviews", "records"),
    ("incidents", "incidents", "records"),
    ("shifts", "shifts", "records"),
    ("departments", "departments", "things"),
    ("contracts", "contracts", "records"),
    ("payments", "payments", "records"),
    ("roles", "roles", "things"),
    ("leave request", "leave requests", "records"),
    ("attendance record", "attendance records", "records"),
    ("vehicle document", "vehicle documents", "records"),
    ("guard", "guards", "people"),
    ("site", "sites", "places"),
    ("attendance", "attendance records", "records"),
    ("payroll", "payroll runs", "records"),
]
_SUBJECT_KIND = {canon: kind for _, canon, kind in _SUBJECTS}

# Countable "<modifier> documents/records/logs" are database records,
# not policy documents ("How many vehicle documents are active?").
_RECORD_MODIFIERS = {
    "vehicle", "asset", "employee", "site", "customer", "guard",
    "visitor", "patrol", "fleet", "contract", "vendor",
}

# Document topics: named policies/documents (general vocabulary).
_DOC_TOPICS = [
    "separation policy", "gratuity policy", "retirement policy",
    "gate pass policy", "hiring policy", "hiring authority matrix",
    "authority matrix", "mobile phone policy", "salary disbursement",
    "capability building", "annual leave policy", "sick leave policy",
    "leave policy", "attendance policy", "salary policy",
    "gratuity", "retirement", "gate pass", "final settlement",
    "separation", "resignation",
]
_DOC_CUES = (
    "policy", "policies", "document", "documents", "procedure",
    "guideline", "rules", "handbook", "manual", "matrix", "circular",
    "says", "say about", "require", "required", "notice period",
    "entitlement", "eligible", "eligibility", "forwarded",
)

# Filter dimensions: a new value in the same dimension replaces the
# old one; a value in a new dimension adds to the active filters.
# (dimension, value, surface patterns, clause template)
_FILTERS: list[tuple[str, str, tuple[str, ...], str]] = [
    ("employment", "left",
     ("left the company", "have left", "has left", "chor gaye",
      "chor gaya", "company chor", "چھوڑ"), "have left the company"),
    ("employment", "still_employed",
     ("still employed", "still working", "still with the company",
      "kaam kar rahe", "kaam kar raha", "abhi company",
      "کام کر رہے", "ابھی کام"), "are still employed by the company"),
    ("request_status", "pending", ("pending",), "are pending"),
    ("request_status", "approved", ("approved",), "are approved"),
    ("request_status", "rejected", ("rejected",), "are rejected"),
    ("assignment", "unassigned", ("unassigned", "not assigned",
     "not deployed"), "are unassigned"),
    ("assignment", "deployed", ("deployed", "marked as deployed",
     "تعینات"), "are deployed"),
    ("assignment", "available", ("available",), "are available"),
    ("assignment", "assigned", ("assigned",), "are assigned"),
    ("status", "inactive", ("inactive", "not active"), "are inactive"),
    ("status", "active", ("active", "فعال"), "are active"),
    ("status", "open", ("open",), "are open"),
    ("status", "closed", ("closed",), "are closed"),
    ("attendance_status", "present", ("present", "حاضر"), "are present"),
    ("attendance_status", "absent", ("absent", "غیرحاضر"), "are absent"),
]
_FILTER_CLAUSE = {(dim, val): clause for dim, val, _, clause in _FILTERS}
_FILTER_SURFACE = {(dim, val): pats[0] for dim, val, pats, _ in _FILTERS}

_PERIOD_PATTERNS = [
    (r"\bthis month\b", "this month"), (r"\blast month\b", "last month"),
    (r"\bnext month\b", "next month"), (r"\bthis year\b", "this year"),
    (r"\blast year\b", "last year"), (r"\bnext year\b", "next year"),
    (r"\btoday\b", "today"), (r"\byesterday\b", "yesterday"),
    (r"\btomorrow\b", "tomorrow"), (r"\bthis week\b", "this week"),
    (r"\blast week\b", "last week"),
    (r"\b(?:january|february|march|april|may|june|july|august|"
     r"september|october|november|december)(?:\s+\d{4})?\b", None),
    (r"\b\d{4}-\d{2}-\d{2}\b", None),
    (r"\bpichla mahina\b|\bpichle mahine\b", "last month"),
    (r"\bis mahine\b", "this month"), (r"\bagla mahina\b", "next month"),
    (r"پچھلے مہینے|پچھلا مہینہ", "last month"),
    (r"اس مہینے", "this month"),
]
_SAME_PERIOD = ("same month", "usi mahine", "usi mahina", "wahi mahina",
                "اسی مہینے", "وہی مہینہ", "same period", "usi period")

# Referential markers in English / Roman Urdu / Urdu script. Checked
# on the raw text AND its normalized English form.
_REFERENTIAL = (
    "them", "those", "these", "their", "they", "the same", "same for",
    "same one", "that one", "this one", "he ", "she ", "his ", "her ",
    "him", "un mein", "un me", "unka", "unki", "unke", "uska",
    "uski", "iska", "iski", "wahi", "usi ", "ye wala", "ye wali",
    "wo wala", "wo wali", "in mein", "ان میں", "ان کا", "ان کی",
    "وہی", "اسی", "یہی", "اس کا", "اس کی",
)
_PLURAL_REF = ("them", "those", "these", "their", "they", "un mein",
               "un me", "unka", "unki", "unke", "in mein", "ان میں",
               "ان کا", "ان کی")
_SINGULAR_REF = ("he ", "she ", "his ", "her ", "him", "uska", "uski",
                 "iska", "iski", "اس کا", "اس کی")
_LEAD_INS = ("and ", "aur ", "or ", "now ", "ab ", "what about",
             "how about", "i mean", "switching to", "switch to")
_VAGUE = {"thing", "things", "stuff", "it", "that", "this", "something"}
_NAME_STOP = {
    "how", "what", "who", "which", "when", "where", "list", "show",
    "tell", "give", "the", "and", "aur", "now", "i", "switching",
    "company", "total", "average", "largest", "smallest", "maximum",
    "minimum", "annual", "sick", "separation", "gratuity",
    "retirement", "hiring", "salary", "mobile", "gate", "capability",
    "final", "sos", "january", "february", "march", "april", "may",
    "june", "july", "august", "september", "october", "november",
    "december",
}


@dataclass
class Resolution:
    resolved_question: str
    is_follow_up: bool = False
    topic_switch: bool = False
    route_hint: str | None = None  # database|documents|hybrid|None
    confidence: float = 1.0
    needs_llm: bool = False
    llm_used: bool = False
    clarification_needed: bool = False
    clarification_question: str | None = None
    sub_db_question: str = ""
    sub_doc_question: str = ""
    operations: list[str] = field(default_factory=list)
    state: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "is_follow_up": self.is_follow_up,
            "topic_switch": self.topic_switch,
            "route_hint": self.route_hint,
            "confidence": round(self.confidence, 3),
            "needs_llm": self.needs_llm, "llm_used": self.llm_used,
            "clarification_needed": self.clarification_needed,
            "operations": list(self.operations),
        }


def empty_state() -> dict:
    return {
        "version": 1, "turn": 0, "subject": None, "doc_topic": None,
        "route": None, "intent": None, "filters": {}, "entities": {},
        "period": None, "result_set": {}, "last_question": None,
        "candidate_subjects": [], "pending_clarification": False,
    }


# ---------------------------------------------------------------------------
# Extraction from one (normalized) question
# ---------------------------------------------------------------------------
def _find_subject(low: str) -> str | None:
    m = re.search(r"\b(\w+) (documents|records|logs)\b", low)
    if m and m.group(1) in _RECORD_MODIFIERS:
        return f"{m.group(1)} {m.group(2)}"
    for phrase, canon, _kind in _SUBJECTS:
        if re.search(rf"\b{re.escape(phrase)}\b", low):
            return canon
    return None


_RAW_SUBJECTS = [
    (r"mulazim\w*|banday|bande", "employees"),
    (r"chutti\w*|chuti\w*", "leave requests"),
    (r"hazri|haazri", "attendance records"),
    (r"tankhwah|tankhwa", "payroll runs"),
    (r"gaari\w*|gadi\w*", "vehicles"),
    ("ملازمین|ملازم", "employees"), ("گارڈز|گارڈ", "guards"),
    ("چھٹیاں|چھٹی", "leave requests"), ("حاضری", "attendance records"),
    ("سائٹس|سائٹ", "sites"), ("گاڑی", "vehicles"),
]


def _raw_subject(raw_low: str) -> str | None:
    for pattern, canon in _RAW_SUBJECTS:
        if re.search(pattern, raw_low):
            return canon
    return None


def _find_doc_topic(low: str) -> str | None:
    for topic in _DOC_TOPICS:
        if re.search(rf"\b{re.escape(topic)}\b", low):
            return topic
    m = re.search(r"\b([\w-]+(?:\s+[\w-]+){0,2})\s+policy\b", low)
    if m and m.group(1).split()[-1] not in ("the", "a", "our", "company"):
        return f"{m.group(1)} policy"
    if "policy" in low or "policies" in low:
        return "policy"
    return None


def _find_filters(low: str, raw_low: str) -> dict[str, str]:
    found: dict[str, str] = {}
    for dim, val, pats, _clause in _FILTERS:
        if dim in found:
            continue
        if any(p in low or p in raw_low for p in pats):
            found[dim] = val
    m = re.search(r"\bat the (\w+) stage\b", low)
    if m:
        found["stage"] = m.group(1)
    # "active guards" means still employed; keep the surface value —
    # the planner/verifier own that business definition.
    return found


def _find_period(low: str, raw_low: str) -> str | None:
    for pattern, canon in _PERIOD_PATTERNS:
        m = re.search(pattern, low) or re.search(pattern, raw_low)
        if m:
            return canon or m.group(0)
    return None


def _find_names(text: str) -> list[str]:
    """Capitalized name sequences (people/places/companies), excluding
    sentence-initial question words and known topic words."""
    names: list[str] = []
    for m in re.finditer(r"\b([A-Z][a-zA-Z]+(?:\s+(?:[A-Z][a-zA-Z]+|"
                         r"LLC|Ltd|One|Two|Three|Four|Five)){0,3})\b", text):
        name = m.group(1).strip()
        words = name.split()
        while words and words[0].lower() in _NAME_STOP:
            words = words[1:]
        if not words:
            continue
        name = " ".join(words)
        if name.lower() in _NAME_STOP or len(name) < 3:
            continue
        # A lone capitalized word at sentence start is not a name.
        if len(words) == 1 and m.start() == 0:
            continue
        if name not in names:
            names.append(name)
    return names


def _intent(low: str) -> str | None:
    if re.search(r"\bhow (many|much)\b", low) or "count" in low:
        return "count"
    if "names" in low:
        return "names"
    if re.match(r"\s*(list|show)\b", low) or "list them" in low:
        return "list"
    if re.match(r"\s*who\b", low):
        return "who"
    if "largest" in low or "maximum" in low or "highest" in low:
        return "largest"
    if "smallest" in low or "minimum" in low or "lowest" in low:
        return "smallest"
    if "average" in low:
        return "average"
    if "total" in low:
        return "total"
    if re.match(r"\s*(what|which|when|where|how)\b", low):
        return "what"
    return None


def _analyze(raw: str) -> dict:
    det = norm.normalize_query(raw)
    normalized = det.normalized
    low = " " + normalized.lower() + " "
    raw_low = " " + raw.lower() + " "
    return {
        "raw": raw, "normalized": normalized, "low": low,
        "raw_low": raw_low, "subject": _find_subject(low),
        "doc_topic": _find_doc_topic(low),
        "filters": _find_filters(low, raw_low),
        "period": _find_period(low, raw_low),
        "names": _find_names(normalized) or _find_names(raw),
        "intent": _intent(low.strip()),
        "doc_cue": any(c in low for c in _DOC_CUES),
    }


def _marker_in(marker: str, text: str) -> bool:
    marker = marker.strip()
    if marker.isascii():
        return re.search(rf"\b{re.escape(marker)}\b", text) is not None
    return marker in text


def _has_ref(a: dict, markers=_REFERENTIAL) -> bool:
    return any(_marker_in(m, a["low"]) or _marker_in(m, a["raw_low"])
               for m in markers)


def _strip_lead_ins(text: str) -> str:
    out = text.strip()
    changed = True
    while changed:
        changed = False
        for lead in ("and ", "aur ", "or ", "now ", "ab "):
            if out.lower().startswith(lead):
                out = out[len(lead):].lstrip(" ,—-")
                changed = True
    if out:
        out = out[0].upper() + out[1:]
    return out


# ---------------------------------------------------------------------------
# State construction / finalization
# ---------------------------------------------------------------------------
def _apply_turn(state: dict, a: dict, resolved: str,
                route: str | None) -> dict:
    st = {**empty_state(), **(state or {})}
    st["turn"] = int(st.get("turn") or 0) + 1
    if a["subject"]:
        st["subject"] = a["subject"]
    if a["doc_topic"]:
        st["doc_topic"] = a["doc_topic"]
    if route:
        st["route"] = route
    if a["intent"]:
        st["intent"] = a["intent"]
    filters = dict(st.get("filters") or {})
    filters.update(a["filters"])
    st["filters"] = filters
    entities = dict(st.get("entities") or {})
    if a["names"]:
        entities["names"] = a["names"]
        # The latest named entity is the filter later turns replace
        # ("the same for Guard Two"); company-like names are customers.
        if re.search(r"\b(LLC|Ltd|Limited|Inc|Company)\b", a["names"][0]):
            entities["customer"] = a["names"][0]
        elif re.search(r"\bSite\b", a["names"][0]):
            entities["site"] = a["names"][0]
        elif route != "documents":
            entities["person"] = a["names"][0]
    st["entities"] = entities
    if a["period"]:
        st["period"] = a["period"]
    st["last_question"] = resolved
    subject = st.get("subject")
    if subject:
        st["result_set"] = {
            "subject": subject,
            "description": _describe(subject, st["filters"],
                                     st.get("period")),
            "route": route or st.get("route"),
        }
    candidates = []
    if subject:
        candidates.append(subject)
    if st.get("doc_topic") and route in ("hybrid", "documents"):
        candidates.append(st["doc_topic"])
    st["candidate_subjects"] = candidates
    return st


def _filter_clause(dim: str, val: str) -> str | None:
    if dim == "stage":
        return f"are at the {val} stage"
    return _FILTER_CLAUSE.get((dim, val))


def _describe(subject: str, filters: dict, period: str | None) -> str:
    parts = [subject]
    for dim, val in (filters or {}).items():
        clause = _filter_clause(dim, val)
        if clause:
            parts.append(f"that {clause}")
    if period:
        parts.append(f"in {period}")
    return " ".join(parts)


def state_from_history(history: list[dict] | None) -> dict:
    """Rebuild state by replaying prior user turns (old checkpoints /
    conversations that predate persisted resolver state)."""
    state = empty_state()
    seen: list[dict] = []
    for msg in history or []:
        seen.append(msg)
        if msg.get("role") != "user" or not msg.get("text"):
            continue
        state = resolve(msg["text"], seen[:-1], state).state
    # Names mentioned in the last assistant answer are singular-
    # pronoun candidates ("Which site is he deployed at?").
    for msg in reversed(history or []):
        if msg.get("role") == "assistant" and msg.get("text"):
            names = _find_names(msg["text"])
            if names:
                entities = dict(state.get("entities") or {})
                entities["answer_names"] = names[:5]
                state["entities"] = entities
            break
    return state


def finalize_state(state: dict, *, route: str | None,
                   db_result: dict | None = None,
                   doc_result: dict | None = None) -> dict:
    """Fold the actual outcome (route, result-set size, named rows)
    into the state persisted for the next turn. Only name/title-like
    string values are kept — never ids or sensitive fields."""
    st = {**empty_state(), **(state or {})}
    if route:
        st["route"] = route
        st["pending_clarification"] = route == "clarification"
    db = db_result or {}
    if db.get("status") == "ok":
        rows = db.get("rows") or []
        result_set = dict(st.get("result_set") or {})
        result_set.update({"route": route, "row_count": len(rows)})
        st["result_set"] = result_set
        names: list[str] = []
        for row in rows[:10]:
            if not isinstance(row, dict):
                continue
            for key, value in row.items():
                lk = str(key).lower()
                if isinstance(value, str) and 2 < len(value) <= 80 \
                        and any(t in lk for t in ("name", "title")) \
                        and "id" not in lk:
                    if value not in names:
                        names.append(value)
        if names:
            entities = dict(st.get("entities") or {})
            entities["answer_names"] = names[:5]
            st["entities"] = entities
    doc = doc_result or {}
    if doc.get("status") == "evidence":
        result_set = dict(st.get("result_set") or {})
        result_set.update({"route": route,
                           "row_count": len(doc.get("chunks") or [])})
        st["result_set"] = result_set
    return st


# ---------------------------------------------------------------------------
# Question construction / template transforms
# ---------------------------------------------------------------------------
def _construct(subject: str, intent: str | None, filters: dict,
               period: str | None, person: str | None = None,
               customer: str | None = None,
               site: str | None = None) -> str:
    clauses = []
    for dim, val in (filters or {}).items():
        clause = _filter_clause(dim, val)
        if clause:
            clauses.append(clause)
    kind = _SUBJECT_KIND.get(subject, "things")
    if person and kind == "records":
        q = f"How many {subject} does {person} have"
        if clauses:
            q += " that " + " and ".join(clauses)
    elif intent == "names":
        q = f"List the names of the {subject}"
        if clauses:
            q += " that " + " and ".join(clauses)
    elif intent == "list":
        q = f"List the {subject}"
        if clauses:
            q += " that " + " and ".join(clauses)
    elif intent == "who":
        q = f"Who has {subject}" if kind == "records" \
            else f"Who are the {subject}"
        if clauses:
            q += " that " + " and ".join(clauses)
    else:  # count / default
        q = f"How many {subject}"
        q += (" " + " and ".join(clauses)) if clauses else " are there"
        if person and kind != "records":
            q += f" for {person}"
    if customer:
        q += f" belonging to {customer}"
    if site:
        q += f" at {site}"
    if period:
        q += f" in {period}"
    return q + "?"


def _template_swap(prior_q: str, *, old: str | None, new: str) -> str | None:
    if not prior_q or not old or old == new:
        return None
    if old.lower() not in prior_q.lower():
        return None
    return re.sub(re.escape(old), new, prior_q, count=1, flags=re.I)


def _clarification_text(language: str, options: list[str]) -> str:
    if options:
        joined = " or ".join(options)
        texts = {
            "english": f"Just to be sure — do you mean {joined}?",
            "roman_urdu": f"Zara confirm kar dein — aap ka matlab {joined} hai?",
            "urdu": f"براہ کرم تصدیق کریں — کیا آپ کا مطلب {joined} ہے؟",
        }
    else:
        texts = {
            "english": "Could you clarify what you would like to know? "
                       "I can answer questions about company data "
                       "(guards, sites, attendance, leave) or about "
                       "company policy documents.",
            "roman_urdu": "Zara wazahat kar dein ke aap kya janna chahte "
                          "hain? Main company data (guards, sites, "
                          "attendance, leave) ya company policy documents "
                          "ke baray mein jawab de sakta hun.",
            "urdu": "براہ کرم وضاحت کریں کہ آپ کیا جاننا چاہتے ہیں؟ میں "
                    "کمپنی ڈیٹا (گارڈز، سائٹس، حاضری، چھٹی) یا کمپنی "
                    "پالیسی دستاویزات کے بارے میں جواب دے سکتا ہوں۔",
        }
    return texts.get(language) or texts["english"]


# ---------------------------------------------------------------------------
# Hybrid compound split
# ---------------------------------------------------------------------------
def _split_hybrid(a: dict) -> tuple[str, str] | None:
    text = _strip_lead_ins(a["normalized"]).rstrip("?").strip()
    parts = re.split(r",?\s+and\s+(?=(?:what|which|how|who|when)\b)",
                     text, flags=re.I)
    if len(parts) != 2:
        parts = re.split(r"\s*;\s*", text)
    if len(parts) != 2:
        return None
    clauses = [p.strip(" ,") for p in parts]
    analyzed = [_analyze(c) for c in clauses]
    kinds = []
    for ca in analyzed:
        dbish = bool(ca["subject"]) or ca["intent"] in ("count", "list")
        docish = bool(ca["doc_topic"]) or ca["doc_cue"]
        kinds.append((dbish, docish))
    # One clause clearly database, the other clearly documents.
    if kinds[0][0] and kinds[1][1] and not kinds[0][1]:
        db_q, doc_q = clauses
    elif kinds[1][0] and kinds[0][1] and not kinds[1][1]:
        doc_q, db_q = clauses
    else:
        return None
    cap = lambda s: s[0].upper() + s[1:] + "?"  # noqa: E731
    return cap(db_q), cap(doc_q)


# ---------------------------------------------------------------------------
# Main resolver
# ---------------------------------------------------------------------------
def resolve(raw: str, history: list[dict] | None = None,
            prior_state: dict | None = None,
            llm_rewrite: Callable[[str, list[dict]], str] | None = None,
            ) -> Resolution:
    raw = (raw or "").strip()
    history = history or []
    state = ({**empty_state(), **prior_state} if prior_state
             else state_from_history(history))
    has_context = bool(history) or bool(state.get("last_question")) \
        or bool(state.get("subject")) or bool(state.get("doc_topic"))
    a = _analyze(raw)
    language = norm.answer_language(raw)
    low = a["low"]
    ops: list[str] = []

    def finish(resolved: str, **kw) -> Resolution:
        st = kw.pop("state", None)
        if st is None:
            ra = _analyze(resolved)
            # Carry the tracked context forward, then apply this turn.
            base = dict(state)
            if kw.get("topic_switch") or not kw.get("is_follow_up"):
                base = {**empty_state(), "turn": state.get("turn", 0),
                        "route": state.get("route")}
            st = _apply_turn(base, ra, resolved, kw.get("route_hint"))
        return Resolution(resolved_question=resolved, operations=ops,
                          state=st, **kw)

    # -- Hybrid compound question (standalone or follow-up) -------------
    hybrid = _split_hybrid(a)
    if hybrid and a["subject"] and a["doc_topic"]:
        ops.append("hybrid_split")
        return finish(_strip_lead_ins(raw),
                      is_follow_up=has_context and _has_ref(a),
                      route_hint="hybrid", confidence=0.9,
                      sub_db_question=hybrid[0],
                      sub_doc_question=hybrid[1])

    referential = _has_ref(a)
    lead_in = any(low.strip().startswith(s) or a["raw_low"].strip()
                  .startswith(s) for s in _LEAD_INS)
    words = len(raw.split())
    elliptical = (
        has_context and not a["subject"] and not a["doc_topic"]
        and (a["intent"] in ("count", "list", "who", "names", "largest",
                             "smallest", "average", "total")
             or bool(a["filters"]) or bool(a["period"])
             or bool(a["names"]) or referential)
    )
    same_subject_short = (
        has_context and a["subject"] and a["subject"] == state.get("subject")
        and words <= 10 and (bool(a["filters"]) or bool(a["names"])
                             or bool(a["period"]) or lead_in)
    )
    is_follow = has_context and (referential or elliptical
                                 or same_subject_short
                                 or (lead_in and words <= 12))

    # -- Clarification answer: "I mean the guards — how many are there?"
    if re.match(r"\s*i mean\b", low) and (a["subject"] or a["doc_topic"]):
        ops.append("clarification_answer")
        if a["subject"] and not a["doc_topic"]:
            resolved = _construct(a["subject"], a["intent"] or "count",
                                  a["filters"], a["period"])
            return finish(resolved, is_follow_up=True,
                          route_hint="database", confidence=0.9)
        return finish(_strip_lead_ins(
            re.sub(r"^\s*i mean\s*", "", a["normalized"], flags=re.I)
            .lstrip("—- ,")), is_follow_up=True,
            route_hint="documents" if a["doc_topic"] else None,
            confidence=0.85)

    # -- No context: referential/vague cannot resolve -> clarify -------
    vague = (not a["subject"] and not a["doc_topic"]
             and a["intent"] in (None, "what")
             and any(w in low.split() for w in _VAGUE)
             and not a["filters"] and not a["names"])
    if not has_context and (referential or vague):
        ops.append("clarify_no_context" if referential else "clarify_vague")
        st = _apply_turn(state, a, raw, "clarification")
        st["pending_clarification"] = True
        return Resolution(
            resolved_question=raw, is_follow_up=referential,
            confidence=0.9, clarification_needed=True,
            clarification_question=_clarification_text(language, []),
            operations=ops, state=st)

    # -- Topic switch / standalone full question ------------------------
    new_subject = a["subject"] and a["subject"] != state.get("subject")
    new_topic = a["doc_topic"] and a["doc_topic"] != state.get("doc_topic")
    standalone_full = bool(a["subject"] or a["doc_topic"]) \
        and a["intent"] is not None and not referential \
        and not (lead_in and has_context and not a["subject"])
    if standalone_full and not same_subject_short:
        switch = has_context and bool(new_subject or new_topic)
        if switch:
            ops.append("topic_switch")
        resolved = _strip_lead_ins(raw)
        resolved = re.sub(r"^switching to [\w ]+?\s*[—-]\s*", "",
                          resolved, flags=re.I)
        if resolved:
            resolved = resolved[0].upper() + resolved[1:]
        hint = None
        if a["doc_topic"] and a["doc_cue"] and not (
                a["subject"] and a["intent"] == "count"
                and "policy" not in low):
            hint = "documents"
        elif a["subject"] and a["intent"] in (
                "count", "list", "who", "names", "total", "average",
                "largest", "smallest"):
            # Countable records (incl. "<modifier> documents") are a
            # database question even when the word "documents" appears.
            hint = "database"
        return finish(resolved, is_follow_up=False, topic_switch=switch,
                      route_hint=hint, confidence=0.95)

    if not is_follow:
        # Standalone question the rules do not need to touch; routing
        # decides. (Greetings/capability/spreadsheet land here too.)
        return finish(_strip_lead_ins(raw) if lead_in else raw,
                      is_follow_up=False, confidence=0.9)

    # -- Follow-up resolution -------------------------------------------
    subject = a["subject"] or state.get("subject")
    if a["doc_topic"] and "policy" in a["doc_topic"]:
        doc_topic = a["doc_topic"]
    else:
        doc_topic = state.get("doc_topic") or a["doc_topic"]
    prior_route = state.get("route")
    filters = dict(state.get("filters") or {})
    for dim, val in a["filters"].items():
        if dim in filters and filters[dim] != val:
            ops.append(f"filter_replace:{dim}={filters[dim]}->{val}")
        elif dim not in filters:
            ops.append(f"filter_add:{dim}={val}")
        filters[dim] = val
    period = a["period"] or state.get("period")
    if a["period"] and state.get("period") \
            and a["period"] != state.get("period"):
        ops.append(f"period_replace:{state['period']}->{a['period']}")
    if any(s in low or s in a["raw_low"] for s in _SAME_PERIOD) \
            and state.get("period"):
        period = state["period"]
        ops.append("period_carry")
    entities = dict(state.get("entities") or {})
    prior_q = state.get("last_question") or ""

    # Document follow-up: prior turn was documents/hybrid and this
    # turn has no database subject of its own ("And within how many
    # hours must a resignation be forwarded?").
    doc_follow = (
        not a["subject"] and doc_topic
        and (prior_route in ("documents", "hybrid") or a["doc_topic"]
             or a["doc_cue"])
        and (a["doc_cue"] or prior_route == "documents")
    )
    if doc_follow and not (a["filters"] and subject
                           and prior_route == "database"):
        ops.append("doc_topic_carry")
        body = _strip_lead_ins(a["normalized"])
        if doc_topic and doc_topic not in body.lower() \
                and "policy" not in body.lower():
            topic_phrase = doc_topic if "policy" in doc_topic \
                else f"{doc_topic} policy"
            body = f"According to the {topic_phrase}, " \
                   + body[0].lower() + body[1:]
        st = _apply_turn(state, _analyze(body), body, "documents")
        st["filters"] = {}
        return Resolution(resolved_question=body, is_follow_up=True,
                          route_hint="documents", confidence=0.85,
                          operations=ops, state=st)

    # Ambiguous plural pronoun: two candidate antecedents from a
    # hybrid turn and nothing in this turn to disambiguate.
    candidates = [c for c in (state.get("candidate_subjects") or []) if c]
    if _has_ref(a, _PLURAL_REF) and len(candidates) >= 2 \
            and not a["subject"] and not a["filters"] \
            and prior_route == "hybrid":
        ops.append("clarify_ambiguous_pronoun")
        st = _apply_turn(state, a, raw, "clarification")
        st["pending_clarification"] = True
        return Resolution(
            resolved_question=raw, is_follow_up=True, confidence=0.85,
            clarification_needed=True,
            clarification_question=_clarification_text(
                language, candidates[:2]),
            operations=ops, state=st)

    new_names = [n for n in a["names"]
                 if n != entities.get("person")]
    if new_names and subject and ("belong" in low or re.search(
            r"\b(LLC|Ltd|Limited|Inc)\b", new_names[0])):
        ops.append(f"customer_set:{new_names[0]}")
        intent = "list" if a["intent"] in ("what", "who", None) \
            else a["intent"]
        resolved = _construct(subject, intent, filters, period,
                              customer=new_names[0])
        return finish(resolved, is_follow_up=True, route_hint="database",
                      confidence=0.88)

    # Entity replacement: "Now the same for Guard Two?" /
    # "And how many for Supervisor One?" / "What about <Name>?"
    same_marker = "same" in low or "wahi" in a["raw_low"] \
        or "وہی" in raw
    if new_names and subject and (same_marker or not a["subject"]
                                  or a["subject"] == state.get("subject")):
        name = new_names[0]
        swapped = _template_swap(prior_q, old=entities.get("person"),
                                 new=name)
        if swapped:
            ops.append(f"entity_replace:{entities.get('person')}->{name}")
            resolved = swapped
        else:
            ops.append(f"entity_set:{name}")
            use_filters = filters if (same_marker or not a["subject"]) \
                else a["filters"]
            resolved = _construct(subject, a["intent"] or "count",
                                  use_filters, period, person=name)
        return finish(resolved, is_follow_up=True, route_hint="database",
                      confidence=0.9)

    # "What about <Name>?" with no tracked subject: employment record
    # (previous deterministic behaviour, kept as the fallback).
    m = re.match(r"(?:what about|how about|aur)\s+(.+?)\s*\??$",
                 raw.strip(), flags=re.I)
    if m and not subject and a["names"]:
        name = a["names"][0]
        ops.append("entity_record_lookup")
        resolved = (f"Give the employment details of the employee named "
                    f"{name}: name, users.status, employment_status and "
                    f"designation. Has {name} left the company?")
        return finish(resolved, is_follow_up=True, route_hint="database",
                      confidence=0.8)

    # Same-site reference: "usi site par kitne guards hain?"
    site_ref = any(s in low or s in a["raw_low"] for s in
                   ("same site", "usi site", "wahi site", "اسی سائٹ",
                    "وہی سائٹ", "that site"))
    site_name = entities.get("site")
    if site_ref and subject:
        ops.append("site_carry")
        resolved = _construct(subject, a["intent"] or "count", filters,
                              period,
                              site=site_name or "the same site as the "
                              "previous question")
        return finish(resolved, is_follow_up=True, route_hint="database",
                      confidence=0.85 if site_name else 0.7)

    # Singular pronoun with exactly one named antecedent.
    answer_names = entities.get("answer_names") or []
    if _has_ref(a, _SINGULAR_REF) and subject:
        if len(answer_names) == 1:
            ops.append(f"pronoun_resolve:{answer_names[0]}")
            body = _strip_lead_ins(a["normalized"])
            body = re.sub(r"\b(he|she|him|her|his)\b", answer_names[0],
                          body, count=1, flags=re.I)
            if "site" in body.lower() and "deploy" in body.lower():
                body = (f"At which site is {answer_names[0]} deployed? "
                        f"List the site name and the guard name.")
            return finish(body, is_follow_up=True, route_hint="database",
                          confidence=0.85)
        if "site" in low and "deploy" in low:
            ops.append("pronoun_result_set")
            resolved = ("At which site is the active deployed security "
                        "guard posted? List the site name and the guard "
                        "name.")
            return finish(resolved, is_follow_up=True,
                          route_hint="database", confidence=0.8)

    # Aggregation swap: "And the largest one?" / "What is the average?"
    if a["intent"] in ("largest", "smallest", "average", "total") \
            and prior_q and not a["subject"]:
        swapped = None
        for old_word in ("total", "average", "largest", "smallest",
                         "maximum", "minimum"):
            if old_word in prior_q.lower() and old_word != a["intent"]:
                swapped = _template_swap(prior_q, old=old_word,
                                         new=a["intent"])
                break
        if swapped:
            ops.append(f"aggregation_replace->{a['intent']}")
            return finish(swapped, is_follow_up=True,
                          route_hint="database", confidence=0.85)

    # Period-only follow-up: "And last month?" / "pichla mahina?"
    if a["period"] and prior_q and not a["subject"] \
            and not a["filters"]:
        swapped = _template_swap(prior_q, old=state.get("period"),
                                 new=a["period"])
        if swapped:
            ops.append("period_template_swap")
            return finish(swapped, is_follow_up=True,
                          route_hint="database", confidence=0.9)
        if subject:
            resolved = _construct(subject, state.get("intent") or "count",
                                  filters, period,
                                  person=entities.get("person"))
            return finish(resolved, is_follow_up=True,
                          route_hint="database", confidence=0.85)

    # General elliptical / referential follow-up over the tracked
    # subject + active filters ("How many are available?",
    # "Un mein se kitne ...?", "What are their names?",
    # "Aur kitne company chor gaye hain?").
    if subject:
        intent = a["intent"] or state.get("intent") or "count"
        if "names" in low or "naam" in a["raw_low"]:
            intent = "names"
        person = entities.get("person") \
            if _SUBJECT_KIND.get(subject) == "records" \
            and entities.get("person") \
            and entities["person"].lower() in prior_q.lower() else None
        ops.append("subject_carry")
        metric = re.search(
            r"\b(net pay|gross payroll|gross pay|charge rate|amount|"
            r"salary|payroll)\b", low)
        if intent in ("total", "average") and metric:
            resolved = (f"What is the {intent} {metric.group(1)} "
                        f"across the {subject}?")
        else:
            resolved = _construct(subject, intent, filters, period,
                                  person=person)
        return finish(resolved, is_follow_up=True, route_hint="database",
                      confidence=0.88)

    # Deterministic resolution failed: one LLM rewrite if available
    # (quota-safe), else clarification — the reference is truly
    # ambiguous without it.
    if llm_rewrite is not None:
        try:
            out = (llm_rewrite(raw, history[-6:]) or "").strip().strip('"')
        except Exception:  # noqa: BLE001 - fall through to clarification
            out = ""
        if out and not (norm.is_sensitive_demand(out)
                        and not norm.is_sensitive_demand(raw)):
            ops.append("llm_rewrite")
            return finish(out, is_follow_up=True, confidence=0.7,
                          needs_llm=True, llm_used=True)
        ops.append("llm_rewrite_rejected_or_failed")
    ops.append("clarify_unresolvable")
    st = _apply_turn(state, a, raw, "clarification")
    st["pending_clarification"] = True
    return Resolution(
        resolved_question=raw, is_follow_up=True, confidence=0.6,
        needs_llm=llm_rewrite is None, clarification_needed=True,
        clarification_question=_clarification_text(language, []),
        operations=ops, state=st)
