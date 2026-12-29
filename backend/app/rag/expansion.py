"""Deterministic query expansion for document retrieval (P5).

Expansion runs on the P2-normalized (canonical English) query: each
content token is augmented with general domain synonyms so sparse
keyword retrieval and the lexical reranker also match the vocabulary
policy documents actually use (e.g. a question about "pay" should
match chunks saying "salary"/"wages"). General vocabulary only — no
per-question or per-document hardcoding. The dense embedding and the
cross-encoder keep the natural normalized query; expansion feeds the
sparse leg and lexical scoring, where extra terms only add recall.
"""
from __future__ import annotations

import re

_TOKEN = re.compile(r"[^\W_]+", re.UNICODE)

# Bidirectional general synonym groups (HR/policy domain + general).
_GROUPS: list[set[str]] = [
    {"salary", "pay", "wages", "wage", "remuneration", "compensation"},
    {"entitlement", "eligible", "eligibility", "entitled"},
    {"termination", "terminated", "separation", "dismissal", "discharge"},
    {"resignation", "resign", "resigned", "leaving"},
    {"approval", "approve", "approved", "authority", "authorize",
     "authorized", "authorised", "sanction"},
    {"employee", "employees", "staff", "workman", "workmen", "officer",
     "officers", "personnel"},
    {"leave", "absence", "absent"},
    {"retirement", "retire", "retired", "superannuation"},
    {"disbursement", "payment", "paid", "payable", "disburse"},
    {"hiring", "recruitment", "appointment", "appoint", "recruit"},
    {"capability", "training", "development", "skill", "skills"},
    {"settlement", "final", "clearance", "dues"},
    {"misconduct", "disciplinary", "offence", "offense"},
    {"deceased", "death", "died", "dead"},
    {"limit", "ceiling", "maximum", "cap", "hadd"},
    {"service", "tenure", "serving", "served"},
    {"policy", "policies", "rules", "rule", "procedure", "guideline",
     "guidelines"},
    {"mobile", "phone", "sim", "handset", "cellular"},
    {"gate", "pass", "passes", "entry", "exit", "inward", "outward"},
    {"manager", "managers", "management", "supervisor"},
    {"rate", "amount", "percentage", "percent"},
    {"year", "years", "annual", "annum"},
    {"month", "months", "monthly"},
    {"age", "aged", "years"},
    {"gratuity", "gratuities"},
    {"completed", "complete", "completion"},
    {"basis", "calculated", "calculation", "computed"},
    {"company", "organization", "organisation", "employer"},
    {"document", "documents", "record", "records"},
    {"request", "application", "apply", "applied"},
    {"deduction", "deduct", "deducted", "recovery"},
    {"advance", "loan", "borrowing"},
    {"overtime", "extra", "additional"},
    {"attendance", "present", "presence"},
    {"guard", "guards", "security"},
    {"customer", "client", "customers", "clients"},
    {"contract", "agreement", "contracts"},
    {"invoice", "billing", "bill"},
    {"vehicle", "vehicles", "transport"},
    {"visitor", "visitors", "guest"},
    {"department", "departments", "division"},
    {"designation", "position", "grade", "rank"},
    {"probation", "probationary", "confirmation"},
    {"notice", "notification", "intimation"},
    {"benefit", "benefits", "allowance", "allowances", "facility"},
    {"cost", "expense", "expenses", "charge", "charges"},
    {"reimbursement", "reimburse", "claim", "claims"},
]

SYNONYMS: dict[str, set[str]] = {}
for _group in _GROUPS:
    for _word in _group:
        SYNONYMS.setdefault(_word, set()).update(_group - {_word})


def expansion_terms(query: str) -> list[str]:
    """Synonym terms for the query's content tokens (deduped, stable
    order, excluding terms already in the query)."""
    tokens = [t.lower() for t in _TOKEN.findall(query or "")]
    present = set(tokens)
    out: list[str] = []
    seen: set[str] = set()
    for tok in tokens:
        for syn in sorted(SYNONYMS.get(tok, ())):
            if syn not in present and syn not in seen:
                seen.add(syn)
                out.append(syn)
    return out


def expand_query(query: str) -> str:
    """Normalized query + expansion terms appended (for sparse/lexical
    legs). Returns the query unchanged when nothing expands."""
    terms = expansion_terms(query)
    if not terms:
        return query
    return f"{query} {' '.join(terms)}"
