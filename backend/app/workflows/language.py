"""Follow-up detection/rewriting (spec §9) + language helpers.

Language detection and Roman Urdu / Urdu -> English expansion live in
the unified normalization layer (app.normalization, P2); this module
keeps the follow-up logic and thin wrappers for older callers.
Design rule: the LLM is used for follow-up rewriting ONLY when no
deterministic rule applies.

Superseded by the P4 context resolver
(app.workflows.context_resolver), which the graph's context node now
uses; these helpers remain for older callers/tests.
"""
from __future__ import annotations

import re

from app import normalization as _norm

_TOKEN = re.compile(r"[a-zA-Z']+")


def detect_language(text: str) -> str:
    """Answer language: 'urdu' | 'roman_urdu' | 'english'. Delegates to
    the unified normalization layer (P2); mixed input answers in its
    dominant user language."""
    return _norm.answer_language(text)


# ---------------------------------------------------------------------------
# Roman Urdu / Urdu -> English expansion. Superseded by the unified
# normalization layer (app.normalization, P2); these wrappers keep the
# old API for any remaining callers.
# ---------------------------------------------------------------------------
def expand_roman_urdu(text: str) -> str:
    return _norm.normalize_query(text).normalized


def ru_coverage(text: str) -> float:
    """Deterministic normalization confidence (0..1). Low -> caller may
    fall back to one LLM translation."""
    return _norm.normalize_query(text).confidence


# ---------------------------------------------------------------------------
# Follow-up handling (spec §9)
# ---------------------------------------------------------------------------
_FOLLOWUP_STARTERS = (
    "aur ", "or ", "and ", "what about", "how about", "how many of them",
    "how many of those", "un mein", "un me se", "un mein se", "unka",
    "iska", "uska", "which site", "where is he", "where is she",
    "who are they", "their names", "show me their", "show their",
    "wo kis", "ye kis", "and what", "and which", "and who", "and how",
)
_REFERENTIAL = {
    "them", "they", "their", "those", "these", "un", "unka", "unki", "unke",
    "iska", "iski", "iske", "uska", "uski", "uske", "wo", "ye", "it", "that",
    "he", "she", "his", "her", "him",
}


def is_followup(text: str) -> bool:
    t = " ".join(text.lower().strip().split())
    normalized = _norm.normalize_query(text).normalized.lower()
    if normalized != t and is_followup(normalized):
        return True
    if any(w in t for w in ("thank", "thanks", "shukriya", "hello", "salam")):
        return False
    if any(t.startswith(s) for s in _FOLLOWUP_STARTERS):
        return True
    tokens = _TOKEN.findall(t)
    if len(tokens) <= 8 and any(tok.lower() in _REFERENTIAL for tok in tokens):
        return True
    return False


def deterministic_rewrite(current: str, history: list[dict]) -> str | None:
    """Safe carry-over rewrites for common follow-up shapes. Returns a
    standalone question, or None when no rule applies (caller may then
    use one LLM rewrite call). `history` is the conversation's message
    log; the previous USER question anchors the context."""
    prev_user = next(
        (m["text"] for m in reversed(history) if m.get("role") == "user"), None
    )
    if not prev_user:
        return None
    cur = " ".join(current.strip().split())
    low = cur.lower()
    prev_low = prev_user.lower()

    # Policy follow-up: the current message is already a full question
    # about policy/documents — it stands alone; just drop the lead-in.
    if "polic" in low or "document" in low:
        return re.sub(r"^(and|aur|or)\s+", "", cur, flags=re.I)

    # "How many of them are active?" over a deployed set.
    if "of them" in low and "active" in low and "deploy" in prev_low:
        return ("How many deployed security guards are active "
                "(still employed, users.status = 1)?")

    # "Which site is he deployed at?" over a deployed-guard context.
    if "site" in low and "deploy" in low and "deploy" in prev_low:
        return ("At which site is the active deployed security guard "
                "posted? List the site name and the guard name.")

    # "What about <Name>?" — entity swap: ask for that person's record
    # WITHOUT carrying over the previous question's filters.
    m = re.match(r"(?:what about|how about|aur)\s+(.+?)\s*\??$", cur, flags=re.I)
    if m:
        name = m.group(1).strip()
        if name and len(name) <= 60:
            return (f"Give the employment details of the employee named "
                    f"{name}: name, users.status, employment_status and "
                    f"designation. Has {name} left the company?")
    return None
