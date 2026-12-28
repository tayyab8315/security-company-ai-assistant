"""Admin-managed runtime configuration overrides (spec §14).

Values live in the app-DB `admin_settings` table, written only through
the admin API (audited). Reads are cached briefly; any DB failure falls
back to environment/config defaults (fail-safe, never fail-open on
secrets — no credential keys are allowed here).
"""
from __future__ import annotations

import time

ALLOWED_KEYS = {
    "llm_primary_provider": "Primary LLM provider: gemini | openrouter",
    "gemini_model": "Gemini model name for all tasks",
    "rag_top_k": "Document retrieval top-k (1-20)",
    "prompt_sql_extra": "Extra instruction appended to the Text-to-SQL system prompt",
    "prompt_rag_extra": "Extra instruction appended to the document-answer system prompt",
}

_cache: dict[str, str] = {}
_cache_at: float = 0.0
_TTL = 5.0


def get_overrides() -> dict[str, str]:
    global _cache, _cache_at
    now = time.time()
    if now - _cache_at < _TTL:
        return dict(_cache)
    try:
        from app.database.models import AdminSetting
        from app.database.session import get_session_factory

        factory = get_session_factory()
        with factory() as db:
            rows = db.query(AdminSetting).all()
            _cache = {r.key: r.value for r in rows if r.key in ALLOWED_KEYS}
    except Exception:  # noqa: BLE001 - config defaults remain authoritative
        _cache = {}
    _cache_at = now
    return dict(_cache)


def invalidate() -> None:
    global _cache_at
    _cache_at = 0.0
