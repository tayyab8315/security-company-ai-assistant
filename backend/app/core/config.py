"""Application settings loaded from environment / .env (pydantic-settings).

No secret has a usable default: database passwords and the JWT secret must be
provided through the environment. The OpenRouter key may be empty, in which
case the LLM gateway reports itself unconfigured instead of failing obscurely.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_env: str = "dev"
    app_host: str = "127.0.0.1"
    app_port: int = 8000

    jwt_secret: str = Field(default="", description="HS256 signing secret")
    jwt_algorithm: str = "HS256"
    jwt_expire_minutes: int = 60

    business_db_host: str = "127.0.0.1"
    business_db_port: int = 3306
    business_db_name: str = "a_ashfaque_dev"
    business_db_user: str = "secapp_ro"
    business_db_password: str = ""

    app_db_host: str = "127.0.0.1"
    app_db_port: int = 5432
    app_db_name: str = "security_assistant_app"
    app_db_user: str = "secapp_app"
    app_db_password: str = ""

    redis_url: str = "redis://127.0.0.1:6379/0"
    qdrant_url: str = "http://127.0.0.1:6333"

    openrouter_api_key: str = ""
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    openrouter_model_routing: str = "openai/gpt-4o-mini"
    openrouter_model_planning: str = "openai/gpt-4o-mini"
    openrouter_model_sql: str = "openai/gpt-4o"
    openrouter_model_rag: str = "openai/gpt-4o-mini"
    openrouter_model_verification: str = "openai/gpt-4o-mini"
    openrouter_model_response: str = "openai/gpt-4o-mini"
    openrouter_allowed_providers: str = "OpenAI,Anthropic,Google,Meta"
    openrouter_timeout_seconds: float = 60.0
    openrouter_max_retries: int = 2

    # --- LLM provider selection (Phase 6 follow-up: Gemini support) ---
    # LLM_PRIMARY_PROVIDER picks which provider the gateway tries first
    # ("openrouter" | "gemini"). Default stays "openrouter" so existing
    # deployments see no behaviour change. The gateway fails over ONCE to
    # the other provider on transient errors (HTTP 429 / 5xx / timeout)
    # when that provider's key is configured; see app/llm/gateway.py.
    llm_primary_provider: str = "openrouter"

    # Google Gemini via its OpenAI-compatible endpoint. The key is read
    # ONLY from the environment / .env (GEMINI_API_KEY) — it is never
    # stored in code or in this repo.
    gemini_api_key: str = ""
    gemini_base_url: str = "https://generativelanguage.googleapis.com/v1beta/openai"
    # Default updated 2026-12-28: gemini-2.5-flash returns HTTP 404
    # "no longer available to new users" for new API keys (verified in
    # GitHub Codespaces); gemini-3.5-flash-lite works. Env override:
    # GEMINI_MODEL / GEMINI_MODEL_<TASK>.
    gemini_model: str = "gemini-3.5-flash-lite"
    # Per-task overrides; empty string means "use gemini_model".
    gemini_model_routing: str = ""
    gemini_model_planning: str = ""
    gemini_model_sql: str = ""
    gemini_model_rag: str = ""
    gemini_model_verification: str = ""
    gemini_model_response: str = ""
    gemini_timeout_seconds: float = 60.0
    gemini_max_retries: int = 2
    # gemini-2.5-flash spends output tokens on internal "thinking" before
    # any visible text; a small max_tokens can therefore return EMPTY
    # visible output. Gemini calls always carry at least this budget
    # (floor: 2048, comfortably >= the 1024 minimum) unless the caller
    # explicitly requests more. See docs/gemini_provider.md.
    gemini_max_tokens: int = 2048

    schema_catalog_path: str = "docs/schema_catalog.json"

    # --- Phase 4: document RAG + spreadsheet analysis ---
    document_storage_dir: str = "storage/documents"
    document_max_size_mb: int = 20
    embedding_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    qdrant_documents_collection: str = "documents"
    rag_top_k: int = 5
    # P5: larger candidate pool for the semantic reranker to re-order.
    rag_candidate_k: int = 50
    rag_min_dense_score: float = 0.22
    # P5 weighted RRF fusion (dense leg slightly favoured: sparse is
    # hashed-TF, dense is the multilingual MiniLM).
    rag_dense_weight: float = 1.0
    rag_sparse_weight: float = 0.85
    rag_expansion_enabled: bool = True
    # P5 semantic cross-encoder reranker (free/local fastembed ONNX).
    # Model files download into reranker_cache_dir (gitignored via
    # storage/); if unavailable, retrieval falls back to the lexical
    # reranker. Set RERANKER_ENABLED=false to disable.
    reranker_enabled: bool = True
    reranker_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    reranker_cache_dir: str = "storage/model_cache"
    # P6 claim-level grounding: verify every document/hybrid answer
    # claim against the retrieved chunks before it ships. Semantic
    # rescue reuses models retrieval already loaded (no extra load).
    # The LLM judge is OFF by default (quota-safe): when enabled it
    # runs at most once per answer, only for low-confidence claims.
    claim_grounding_enabled: bool = True
    claim_grounding_semantic_enabled: bool = True
    claim_grounding_llm_judge_enabled: bool = False
    claim_grounding_min_coverage: float = 0.60
    chunk_target_chars: int = 800
    chunk_overlap_chars: int = 100
    spreadsheet_max_rows: int = 20000

    @property
    def document_storage_root(self) -> Path:
        p = Path(self.document_storage_dir)
        return p if p.is_absolute() else PROJECT_ROOT / p

    @property
    def business_db_url(self) -> str:
        return (
            f"mariadb+pymysql://{self.business_db_user}:{self.business_db_password}"
            f"@{self.business_db_host}:{self.business_db_port}/{self.business_db_name}"
        )

    @property
    def app_db_url(self) -> str:
        return (
            f"postgresql+psycopg://{self.app_db_user}:{self.app_db_password}"
            f"@{self.app_db_host}:{self.app_db_port}/{self.app_db_name}"
        )

    @property
    def catalog_file(self) -> Path:
        p = Path(self.schema_catalog_path)
        return p if p.is_absolute() else PROJECT_ROOT / p

    @property
    def allowed_providers(self) -> list[str]:
        return [p.strip() for p in self.openrouter_allowed_providers.split(",") if p.strip()]

    def model_for(self, task: str) -> str:
        mapping = {
            "routing": self.openrouter_model_routing,
            "planning": self.openrouter_model_planning,
            "sql": self.openrouter_model_sql,
            "rag": self.openrouter_model_rag,
            "verification": self.openrouter_model_verification,
            "response": self.openrouter_model_response,
        }
        if task not in mapping:
            raise ValueError(f"Unknown LLM task: {task!r}")
        return mapping[task]

    def gemini_model_for(self, task: str) -> str:
        """Per-task Gemini model; GEMINI_MODEL_<TASK> overrides GEMINI_MODEL."""
        mapping = {
            "routing": self.gemini_model_routing,
            "planning": self.gemini_model_planning,
            "sql": self.gemini_model_sql,
            "rag": self.gemini_model_rag,
            "verification": self.gemini_model_verification,
            "response": self.gemini_model_response,
        }
        if task not in mapping:
            raise ValueError(f"Unknown LLM task: {task!r}")
        from app.core.admin_config import get_overrides
        return mapping[task] or get_overrides().get("gemini_model") or self.gemini_model

    def model_for_provider(self, provider: str, task: str) -> str:
        if provider == "gemini":
            return self.gemini_model_for(task)
        if provider == "openrouter":
            return self.model_for(task)
        raise ValueError(f"Unknown LLM provider: {provider!r}")

    @property
    def primary_provider(self) -> str:
        """Normalised primary provider; admin override wins over env."""
        from app.core.admin_config import get_overrides
        value = get_overrides().get("llm_primary_provider") or self.llm_primary_provider
        return "gemini" if value.strip().lower() == "gemini" else "openrouter"

    def provider_configured(self, provider: str) -> bool:
        if provider == "gemini":
            return bool(self.gemini_api_key)
        if provider == "openrouter":
            return bool(self.openrouter_api_key)
        raise ValueError(f"Unknown LLM provider: {provider!r}")


@lru_cache
def get_settings() -> Settings:
    return Settings()
