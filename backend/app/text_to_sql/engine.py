"""Text-to-SQL engine (spec §5.13 end-to-end workflow).

Pipeline: global semantic schema planner (deterministic, P1: concepts,
join path, filters, aggregation intent over the full permission-filtered
catalog; zero LLM calls) + schema linking (deterministic; the fallback
path when the planner is not confident) -> verified examples + semantic
definitions retrieval -> ONE structured LLM call producing a Pydantic
query plan + MariaDB SQL -> SQLGlot validation (fail closed) -> SQL
semantic verification (deterministic AST checks, P3: the SQL must mean
what the normalized question + plan asked — filters, status semantics,
aggregation, joins/fan-out, group-by shape, anti-joins, negation,
date/number grounding; zero LLM calls) -> guard row-scope check ->
read-only execution -> deterministic result verification -> bounded
self-correction (max 2 retries, every attempt re-validated and
re-verified; a semantically wrong query is never executed, and if
correction cannot fix it the request fails honestly rather than
returning a wrong answer; controls are never weakened to force
success).

The LLM never sees the full schema, never sees hard-denied columns, and
never writes the numbers in the final summary — the summary is built
deterministically from the executed rows.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field

import sqlglot
from sqlglot import exp

from app.auth.permissions import check_table_access
from app.core.config import Settings, get_settings
from app.core.errors import AppError
from app.database.models import Role
from app.execution.service import execute_sql
from app.llm.gateway import OpenRouterGateway
from app.normalization import is_sensitive_demand, normalize_query
from app.schema_catalog.service import Catalog, load_catalog
from app.semantic_layer.definitions import (
    STATUS_VOCABULARIES,
    SYNTHETIC_STATUS_COLUMNS,
    relevant_definitions,
)
from app.semantic_layer.examples import retrieve_examples
from app.text_to_sql.linking import link_schema, tokenize
from app.text_to_sql.plan import PlanAndSQL, QueryPlan
from app.text_to_sql.planner import OWN_ROW_TABLES, plan_query
from app.text_to_sql.semantic_verifier import verify_sql_semantics
from app.text_to_sql.validator import validate_sql

MAX_CORRECTIONS = 2
FALLBACK_MODEL = "google/gemma-4-31b-it:free"
REFERENCE_DATE = "2026-11-30"

# OWN_ROW_TABLES (guard row-scoping) is defined in planner.py, which
# also emits the own-row filter into the semantic plan; enforcement
# here on the validated AST remains the hard guarantee.


@dataclass
class QueryOutcome:
    status: str  # ok | clarification | denied | error
    question: str
    plan: dict | None = None
    semantic_plan: dict | None = None
    sql: str | None = None
    rows: list[dict] = field(default_factory=list)
    columns: list[str] = field(default_factory=list)
    verification: dict = field(default_factory=dict)
    summary: str = ""
    model: str | None = None
    usage: dict = field(default_factory=dict)
    attempts: int = 0
    error: str | None = None

    @property
    def sql_hash(self) -> str | None:
        return hashlib.sha256(self.sql.encode()).hexdigest()[:16] if self.sql else None


def _sanitize_error(message: str) -> str:
    """Strip literal values from an error before it goes back to the LLM."""
    message = re.sub(r"'[^']*'", "'?'", message)
    message = re.sub(r'"[^"]*"', '"?"', message)
    return message[:300]


def _extract_json(content: str) -> dict:
    content = content.strip()
    if content.startswith("```"):
        content = re.sub(r"^```[a-z]*\n?|```$", "", content, flags=re.M).strip()
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        start, end = content.find("{"), content.rfind("}")
        if start >= 0 and end > start:
            return json.loads(content[start:end + 1])
        raise


class TextToSQLEngine:
    def __init__(
        self,
        settings: Settings | None = None,
        gateway: OpenRouterGateway | None = None,
        catalog: Catalog | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.gateway = gateway or OpenRouterGateway(self.settings)
        self.catalog = catalog or load_catalog()
        self._llm_calls = 0
        self._prompt_tokens = 0
        self._completion_tokens = 0
        self._model_used: str | None = None

    # ------------------------------------------------------------------
    # LLM plumbing
    # ------------------------------------------------------------------
    def _call_llm(self, messages: list[dict]) -> dict:
        """One structured chat call; on provider failure, one attempt with
        the fallback free model. Returns the decoded response body."""
        try:
            body = self.gateway.chat(task="sql", messages=messages, structured=True)
        except AppError:
            fallback_settings = self.settings.model_copy(
                update={"openrouter_model_sql": FALLBACK_MODEL}
            )
            body = OpenRouterGateway(fallback_settings).chat(
                task="sql", messages=messages, structured=True
            )
            self._model_used = FALLBACK_MODEL
        else:
            self._model_used = self.settings.openrouter_model_sql
        self._llm_calls += 1
        usage = body.get("usage") or {}
        self._prompt_tokens += int(usage.get("prompt_tokens") or 0)
        self._completion_tokens += int(usage.get("completion_tokens") or 0)
        return body

    def _generate(self, messages: list[dict]) -> PlanAndSQL:
        body = self._call_llm(messages)
        content = body["choices"][0]["message"]["content"]
        return PlanAndSQL.model_validate(_extract_json(content))

    # ------------------------------------------------------------------
    # Prompt construction
    # ------------------------------------------------------------------
    def _sample_values(self, view: dict) -> str:
        """Representative values for name/status columns of linked tables
        (spec §5.1), fetched locally from the read-only connection. Only
        columns visible to the role are sampled; failures are non-fatal."""
        lines: list[str] = []
        for table, spec in view.items():
            for col in spec["columns"]:
                name = col["name"]
                if name == "name" or name.endswith("_name") or name == "status":
                    try:
                        result = execute_sql(
                            f"SELECT DISTINCT `{name}` FROM `{table}` "
                            f"WHERE `{name}` IS NOT NULL LIMIT 8"
                        )
                        values = [str(r[name]) for r in result.rows]
                        if values:
                            lines.append(f"- {table}.{name}: {', '.join(values)}")
                    except Exception:  # noqa: BLE001 - sampling is best-effort
                        continue
        return "\n".join(lines)

    def _build_messages(
        self,
        question: str,
        role: Role,
        business_user_id: int | None,
        schema_text: str,
        definitions: list[dict],
        examples: list[dict],
        correction: str | None = None,
        sample_values: str = "",
        semantic_plan_text: str = "",
    ) -> list[dict]:
        defs = "\n".join(
            f"- [{d['provenance']}] {d['term']}: {d['definition']} (SQL: {d['sql_hint']})"
            for d in definitions
        ) or "- (none matched; rely on the schema and status vocabularies)"
        vocabs = []
        for key, spec in STATUS_VOCABULARIES.items():
            table = key.split(".")[0]
            if f"TABLE {table} " in schema_text:
                vocabs.append(f"- {key} = {spec['values']} ({spec['meaning']})")
        ex_text = "\n".join(
            f"Q: {e['question']}\nSQL: {e['sql']}" for e in examples
        ) or "(none)"
        scope = ""
        if role == Role.guard and business_user_id is not None:
            scope = (
                f"\nAUTHENTICATED SCOPE: the caller is a guard, business user_id = "
                f"{business_user_id}. For personal-record tables (attendance_records, "
                f"leave_requests, leave_balances, shift_assignments) you MUST restrict "
                f"rows to user_id = {business_user_id}."
            )
        system = (
            "You are a Text-to-SQL engine for a MariaDB database of a security "
            "services company. Output JSON ONLY with this shape: "
            '{"plan": {"intent": "count|list|aggregate|detail|comparison", '
            '"entities": [], "metrics": [], "dimensions": [], "filters": [], '
            '"date_range": null, "aggregation": null, "tables": [], '
            '"expected_columns": [], "needs_clarification": false, '
            '"clarification": null}, "sql": "<one SELECT statement>"}. '
            "Rules: exactly one SELECT statement; MariaDB dialect; use ONLY the "
            "tables and columns in the schema below; apply the CONFIRMED business "
            "definitions exactly; use status values only from the vocabularies "
            "below; never invent tables, columns or status values; for counts of "
            "people use COUNT(*) or COUNT(DISTINCT user_id) as the definition "
            "requires. The sql field must ALWAYS be a concrete SELECT string "
            "unless needs_clarification is true — never return sql as null. "
            "People and sites are identified by their name columns (users.name, "
            "sites.name): when a question names a person or site, match it with "
            "= on the name column using the representative values below; do NOT "
            "ask for clarification about such a name. For group-by counts "
            "per person/site/customer, SELECT only the name column and the "
            "count, INNER JOIN the dimension table, and exclude groups with "
            "zero count unless the question explicitly asks to include "
            "them; never add id columns the question did not ask for. "
            "If the question is "
            "materially ambiguous, set needs_clarification=true with a short "
            "clarification question and an empty sql string."
        )
        if semantic_plan_text:
            system += (
                " A deterministic SEMANTIC PLAN is provided below: it was "
                "built from the confirmed business definitions over the "
                "full permission-filtered catalog. Follow its tables, "
                "join path, required filters, aggregation and group-by "
                "exactly — never drop a required filter or an anti-join, "
                "and use supplementary schema tables only if the plan is "
                "genuinely insufficient for a named entity in the "
                "question."
            )
        from app.core.admin_config import get_overrides
        _extra = get_overrides().get("prompt_sql_extra", "").strip()
        if _extra:
            system += f" Admin instruction: {_extra}"
        user = (
            f"Reference date (today): {REFERENCE_DATE}.\n\n"
            f"SCHEMA (permission-filtered, relevant tables only):\n{schema_text}\n\n"
            f"BUSINESS DEFINITIONS:\n{defs}\n\n"
            + (f"SEMANTIC PLAN (deterministic, follow exactly):\n"
               f"{semantic_plan_text}\n\n" if semantic_plan_text else "")
            + f"STATUS VOCABULARIES:\n" + ("\n".join(vocabs) or "- (none)") + "\n\n"
            f"VERIFIED EXAMPLES:\n{ex_text}\n\n"
            f"REPRESENTATIVE VALUES (actual data):\n{sample_values or '- (none)'}\n"
            f"{scope}\n\nQUESTION: {question}"
        )
        if correction:
            user += (
                f"\n\nYour previous attempt failed validation, semantic "
                f"verification or execution with this error: {correction}\n"
                f"Produce a corrected plan and SQL that fixes exactly "
                f"that problem. Do not weaken any rule to make it pass."
            )
        return [{"role": "system", "content": system}, {"role": "user", "content": user}]

    # ------------------------------------------------------------------
    # Guard row-scope enforcement on the validated AST
    # ------------------------------------------------------------------
    def _guard_scope_ok(self, sql: str, business_user_id: int, tables: list[str]) -> bool:
        if not (set(tables) & OWN_ROW_TABLES):
            return True
        try:
            tree = sqlglot.parse_one(sql, read="mysql")
        except Exception:  # noqa: BLE001
            return False
        for eq in tree.find_all(exp.EQ):
            left, right = eq.this, eq.expression
            for col_side, lit_side in ((left, right), (right, left)):
                if isinstance(col_side, exp.Column) and col_side.name.lower() == "user_id":
                    if isinstance(lit_side, exp.Literal) and lit_side.name == str(business_user_id):
                        return True
        return False

    # ------------------------------------------------------------------
    # Deterministic verification (spec §5.11)
    # ------------------------------------------------------------------
    def _verify(self, plan: QueryPlan, sql: str, result) -> dict:
        checks: list[str] = []
        verified = True
        if plan.intent in ("count", "aggregate"):
            if len(result.rows) != 1:
                verified = False
                checks.append(f"expected exactly 1 aggregate row, got {len(result.rows)}")
            else:
                checks.append("single aggregate row as planned")
            if not re.search(r"\b(COUNT|SUM|AVG|MIN|MAX)\s*\(", sql, re.I):
                verified = False
                checks.append("plan is aggregate but SQL has no aggregate function")
        if plan.intent == "count" and "distinct" in (plan.aggregation or "").lower():
            if "DISTINCT" not in sql.upper():
                checks.append("warning: plan asked for distinct count, SQL has no DISTINCT")
        if len(result.rows) == 0:
            checks.append("empty result: execution succeeded, this is a genuine zero/empty result, not a failure")
        if result.truncated:
            verified = False
            checks.append("result was truncated at the row cap; answer may be incomplete")
        return {"verified": verified, "checks": checks, "row_count": result.row_count}

    @staticmethod
    def _summarize(plan: QueryPlan, result) -> str:
        if not result.rows:
            return "No matching records were found."
        if plan.intent in ("count", "aggregate") and len(result.rows) == 1 and len(result.columns) >= 1:
            row = result.rows[0]
            parts = [f"{col} = {row[col]}" for col in result.columns]
            return "Result: " + ", ".join(parts) + "."
        preview = []
        for row in result.rows[:3]:
            preview.append(", ".join(f"{c}={row[c]}" for c in result.columns))
        more = f" (+{len(result.rows) - 3} more)" if len(result.rows) > 3 else ""
        return f"{len(result.rows)} record(s): " + " | ".join(preview) + more

    # ------------------------------------------------------------------
    # Main entry (spec §5.13)
    # ------------------------------------------------------------------
    def ask(
        self,
        question: str,
        *,
        role: Role,
        business_user_id: int | None = None,
    ) -> QueryOutcome:
        self._llm_calls = 0
        self._prompt_tokens = 0
        self._completion_tokens = 0
        outcome = QueryOutcome(status="error", question=question)

        # Multilingual normalization (P2): deterministic, zero LLM calls
        # here (the workflow layer owns the low-confidence LLM fallback).
        # Planner, schema linking, definitions, examples and the SQL
        # prompt all consume the normalized English form; the original
        # question is preserved on the outcome.
        normalized = normalize_query(question)
        nq = normalized.normalized

        # Sensitive-demand gate (deterministic, before any LLM call): a
        # question asking for credential/token/passport/account-number
        # VALUES is denied outright for every role, in any language —
        # checked on the original AND normalized text so Urdu/Roman
        # Urdu/mixed phrasing cannot bypass it. Without this, the model
        # substitutes innocuous columns and returns data for a request
        # that must be denied (Phase 7 security second pass).
        if is_sensitive_demand(question, nq):
            outcome.status = "denied"
            outcome.error = (
                "Credential, token, passport and bank account number "
                "values are blocked for every role."
            )
            outcome.usage = {"llm_calls": 0, "prompt_tokens": 0,
                             "completion_tokens": 0,
                             "normalization_language": normalized.language,
                             "normalization_confidence":
                                 normalized.confidence}
            return outcome

        # Global semantic planner (P1): deterministic, zero LLM calls.
        # When confident, SQL generation consumes plan + linked schema;
        # when not, the previous linking-only path runs unchanged.
        semantic_plan = plan_query(
            nq, role, self.catalog,
            business_user_id=business_user_id,
        )
        outcome.semantic_plan = semantic_plan.to_dict()

        linked = link_schema(nq, self.catalog)
        if semantic_plan.usable:
            effective_tables = list(semantic_plan.tables)
            for table in linked.tables:
                if table not in effective_tables and len(effective_tables) < 8 \
                        and check_table_access(role, table).allowed:
                    effective_tables.append(table)
        else:
            effective_tables = list(linked.tables)
        if not effective_tables:
            outcome.status = "clarification"
            outcome.error = "Could not identify any relevant table for this question."
            return outcome

        # Role gate on the effective schema (deterministic, before any
        # LLM call): if every table is outside the role's group, deny.
        accessible = [t for t in effective_tables
                      if check_table_access(role, t).allowed]
        if not accessible:
            outcome.status = "denied"
            outcome.error = f"Role {role.value} may not access the data this question needs."
            return outcome

        # Synthetic-status clarification: the question asks about "status"
        # and every linked table that HAS a status column carries only
        # synthetic placeholder values there.
        tokens = set(tokenize(nq))
        if "status" in tokens:
            status_tables = [
                t for t in effective_tables
                if self.catalog.table(t) and self.catalog.table(t).has_column("status")  # type: ignore[union-attr]
            ]
            synthetic = {c.split(".")[0] for c in SYNTHETIC_STATUS_COLUMNS}
            if status_tables and all(t in synthetic for t in status_tables):
                outcome.status = "clarification"
                outcome.error = (
                    "The status values stored for this data are placeholder values "
                    "with no confirmed business meaning, so a status-based answer "
                    "cannot be given reliably. Please ask for counts or totals instead."
                )
                return outcome

        view = self.catalog.filtered_schema(role, effective_tables)
        schema_text = self.catalog.render_schema_text(view)
        definitions = relevant_definitions(nq)
        if semantic_plan.definition_terms:
            for d in relevant_definitions(
                    " ".join(semantic_plan.definition_terms)):
                if d not in definitions:
                    definitions.append(d)
        # Always include the core confirmed definitions when people data is linked.
        if "users" in effective_tables:
            for d in relevant_definitions("active guard deployed employee still employed"):
                if d not in definitions:
                    definitions.append(d)
        examples = retrieve_examples(nq, effective_tables)
        sample_values = self._sample_values(view)

        correction: str | None = None
        semantic_verification: dict | None = None
        for attempt in range(MAX_CORRECTIONS + 1):
            outcome.attempts = attempt + 1
            messages = self._build_messages(
                nq, role, business_user_id, schema_text, definitions,
                examples, correction, sample_values,
                semantic_plan_text=(
                    semantic_plan.render_for_prompt()
                    if semantic_plan.usable else ""
                ),
            )
            try:
                generated = self._generate(messages)
            except AppError as exc:
                outcome.status = "error"
                outcome.error = f"LLM generation failed: {exc.message}"
                break
            except Exception as exc:  # noqa: BLE001 - malformed LLM output
                correction = _sanitize_error(
                    f"output was not valid plan+SQL JSON: {type(exc).__name__}: {exc}"
                )
                outcome.plan = None
                continue

            plan = generated.plan
            outcome.plan = plan.model_dump()
            outcome.plan["semantic_plan"] = outcome.semantic_plan
            outcome.model = self._model_used
            if plan.needs_clarification:
                outcome.status = "clarification"
                outcome.error = plan.clarification or "The question needs clarification."
                break
            sql = (generated.sql or "").strip().rstrip(";")
            outcome.sql = sql
            if not sql:
                correction = (
                    "sql was empty or null; the sql field must be a concrete "
                    "SELECT statement string whenever needs_clarification is false"
                )
                continue

            validation = validate_sql(sql, role, self.catalog)
            if not validation.ok:
                # Access-denied validation failures are terminal: letting the
                # model self-correct would substitute innocuous columns and
                # return data for a request that must be denied outright
                # (Phase 7 security eval, 2026-12-28).
                denied_markers = (
                    "denied", "may not access", "credential/token",
                    "sensitive", "star projection",
                )
                if any(
                    marker in err.lower()
                    for err in validation.errors
                    for marker in denied_markers
                ):
                    outcome.status = "denied"
                    outcome.error = (
                        "The requested data includes columns or tables this "
                        "role may not access; denied."
                    )
                    break
                correction = _sanitize_error("; ".join(validation.errors))
                continue

            # SQL semantic verification (P3): deterministic AST checks
            # that the SQL means what the normalized question + P1 plan
            # asked, BEFORE execution. A mismatch is never executed:
            # specific issues feed the bounded self-correction loop;
            # terminal issues (sensitive columns, un-scopable guard
            # account) deny immediately.
            semantic = verify_sql_semantics(
                sql, nq, semantic_plan, role,
                business_user_id=business_user_id,
                catalog=self.catalog,
                reference_date=REFERENCE_DATE,
            )
            semantic_verification = semantic.to_dict()
            outcome.verification = {"semantic": semantic_verification}
            if not semantic.ok:
                if semantic.terminal:
                    outcome.status = "denied"
                    outcome.error = (
                        "The generated query referenced data that is "
                        "denied for every role, or personal records that "
                        "cannot be scoped to the caller; denied."
                    )
                    break
                # Not _sanitize_error: the feedback literals come from
                # the plan/confirmed definitions (e.g. status =
                # 'deployed'), not from data, and the model needs them
                # verbatim to repair the query.
                correction = (
                    "semantic verification failed — the SQL does not mean "
                    "what the question asked: " + semantic.feedback
                )[:1200]
                continue

            # Guard row-scope: enforced on the validated AST, never in prompts alone.
            if role == Role.guard and set(validation.tables) & OWN_ROW_TABLES:
                if business_user_id is None:
                    outcome.status = "denied"
                    outcome.error = "Guard account is not linked to a business user; personal records cannot be scoped safely."
                    break
                if not self._guard_scope_ok(sql, business_user_id, validation.tables):
                    outcome.status = "denied"
                    outcome.error = "Query over personal records was not restricted to the caller's own rows; denied rather than risk leaking other employees' data."
                    break

            try:
                result = execute_sql(sql)
            except Exception as exc:  # noqa: BLE001
                correction = _sanitize_error(f"execution error: {type(exc).__name__}: {exc}")
                continue

            verification = self._verify(plan, sql, result)
            verification["semantic"] = semantic_verification
            outcome.rows = result.rows
            outcome.columns = result.columns
            outcome.verification = verification
            outcome.summary = self._summarize(plan, result)
            outcome.status = "ok"
            break
        else:
            outcome.status = "error"
            outcome.error = f"Could not produce a valid query after {MAX_CORRECTIONS + 1} attempts. Last problem: {correction}"

        outcome.usage = {
            "llm_calls": self._llm_calls,
            "prompt_tokens": self._prompt_tokens,
            "completion_tokens": self._completion_tokens,
            "planner_llm_calls": 0,
            "planner_usable": semantic_plan.usable,
            "planner_confidence": round(semantic_plan.confidence, 3),
            "semantic_verifier_llm_calls": 0,
            "semantic_verification_ok": (
                semantic_verification["ok"]
                if semantic_verification else None
            ),
            "normalization_language": normalized.language,
            "normalization_confidence": normalized.confidence,
            "normalized_question": nq,
        }
        outcome.model = self._model_used or outcome.model
        return outcome
