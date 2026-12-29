"""Global semantic schema planner (P1, 2026-12-29).

Deterministic planner that runs BEFORE SQL generation. It reasons over
the FULL permission-filtered catalog (all tables the caller's role may
access, hard-denied/sensitive columns always excluded) plus the business
concepts in the semantic layer, and produces a structured plan: tables,
join path, filters, aggregation / group-by intent and output hints.

Design rules:

- Zero extra LLM calls. Planning is deterministic code over the catalog
  and the confirmed business definitions; the single existing LLM call
  then consumes plan + linked schema to write SQL. (Gemini free-tier
  quota is the binding constraint, so the planner must not spend it.)
- General only: concepts are reusable business definitions (active
  guard, deployed, unassigned shift, numeric status rule, ...) that
  compose with each other and with catalog scoring. There is no
  per-question hardcoded SQL or question->query mapping.
- Permission-filtered from the start: a table outside the role's group
  never enters the plan, and no hard-denied/sensitive column is ever
  referenced by a filter, join, aggregation or output hint.
- Fail soft, never fail closed on the whole request: when the planner
  cannot produce a confident plan (no candidate table, a required table
  outside the role's access, unconnected tables, too many tables) it
  returns ``usable=False`` with a fallback reason and the engine falls
  back to the previous schema-linking-only path unchanged.
- Confirmed semantics are encoded once, here and in the semantic layer:
  ``users.status`` decides still-employed (1) vs has-left (0);
  ``employment_status`` is the employment stage only and never
  overrides ``users.status``; numeric status columns use 1 = active /
  unblocked, 0 = inactive / blocked across the database.
"""
from __future__ import annotations

import calendar
import re
from dataclasses import dataclass, field

from app.database.models import Role
from app.schema_catalog.service import Catalog, load_catalog
from app.semantic_layer.definitions import (
    CONFIRMED,
    INFERRED,
    STATUS_VOCABULARIES,
    SYNTHETIC_STATUS_COLUMNS,
    TERM_TABLE_SYNONYMS,
)

MAX_PLAN_TABLES = 8
CONFIDENCE_THRESHOLD = 0.55

# Tables whose rows belong to an individual employee: a guard may only
# ever see their own rows in these. Single source of truth — the engine
# imports this set for its AST row-scope enforcement.
OWN_ROW_TABLES = {
    "attendance_records", "leave_requests", "leave_balances", "shift_assignments",
}

# Column-name tokens too generic to score tables on.
_GENERIC_COLUMN_TOKENS = {
    "id", "name", "status", "code", "created", "updated", "at", "by",
    "is", "type", "date", "time",
}

_MONTHS = {
    name.lower(): i
    for i, name in enumerate(calendar.month_name) if name
}
_MONTHS.update({name.lower(): i for i, name in enumerate(calendar.month_abbr) if name})


# ---------------------------------------------------------------------------
# Structured plan
# ---------------------------------------------------------------------------
@dataclass
class PlanFilter:
    table: str
    column: str
    operator: str  # = | != | IN | IS NULL | BETWEEN
    value: object = None
    concept: str = ""
    provenance: str = CONFIRMED

    def sql_fragment(self) -> str:
        col = f"{self.table}.{self.column}"
        if self.operator == "IS NULL":
            return f"{col} IS NULL"
        if self.operator == "IN":
            vals = ", ".join(_literal(v) for v in self.value)  # type: ignore[union-attr]
            return f"{col} IN ({vals})"
        if self.operator == "BETWEEN":
            lo, hi = self.value  # type: ignore[misc]
            return f"{col} BETWEEN {_literal(lo)} AND {_literal(hi)}"
        return f"{col} {self.operator} {_literal(self.value)}"

    def to_dict(self) -> dict:
        return {
            "table": self.table, "column": self.column,
            "operator": self.operator, "value": self.value,
            "concept": self.concept, "provenance": self.provenance,
            "sql": self.sql_fragment(),
        }


@dataclass
class PlanJoin:
    left_table: str
    left_column: str
    right_table: str
    right_column: str
    join_type: str = "inner"  # inner | left_anti
    reason: str = ""

    def sql_fragment(self) -> str:
        on = (f"{self.left_table}.{self.left_column} = "
              f"{self.right_table}.{self.right_column}")
        if self.join_type == "left_anti":
            return (f"LEFT JOIN {self.right_table} ON {on} "
                    f"(anti-join: keep {self.left_table} rows with NO match)")
        return f"JOIN {self.right_table} ON {on}"

    def to_dict(self) -> dict:
        return {
            "left_table": self.left_table, "left_column": self.left_column,
            "right_table": self.right_table, "right_column": self.right_column,
            "join_type": self.join_type, "reason": self.reason,
            "sql": self.sql_fragment(),
        }


@dataclass
class AggregationIntent:
    function: str  # count | sum | avg | min | max
    table: str | None = None
    column: str | None = None  # None with count => COUNT(*)
    distinct: bool = False

    def sql_fragment(self) -> str:
        if self.function == "count" and not self.column:
            return "COUNT(*)"
        distinct = "DISTINCT " if self.distinct else ""
        return f"{self.function.upper()}({distinct}{self.table}.{self.column})"

    def to_dict(self) -> dict:
        return {
            "function": self.function, "table": self.table,
            "column": self.column, "distinct": self.distinct,
            "sql": self.sql_fragment(),
        }


@dataclass
class SemanticPlan:
    intent: str = "list"  # count | list | aggregate | detail | comparison
    concepts: list[str] = field(default_factory=list)
    definition_terms: list[str] = field(default_factory=list)
    primary_table: str | None = None
    tables: list[str] = field(default_factory=list)
    joins: list[PlanJoin] = field(default_factory=list)
    filters: list[PlanFilter] = field(default_factory=list)
    aggregation: AggregationIntent | None = None
    group_by: list[str] = field(default_factory=list)  # "table.column"
    output_columns: list[str] = field(default_factory=list)  # "table.column"
    limit: int | None = None
    confidence: float = 0.0
    usable: bool = False
    fallback_reason: str | None = None
    notes: list[str] = field(default_factory=list)
    candidate_scores: dict[str, float] = field(default_factory=dict)
    llm_calls: int = 0  # planner is deterministic by design

    def to_dict(self) -> dict:
        return {
            "intent": self.intent,
            "concepts": list(self.concepts),
            "primary_table": self.primary_table,
            "tables": list(self.tables),
            "joins": [j.to_dict() for j in self.joins],
            "filters": [f.to_dict() for f in self.filters],
            "aggregation": self.aggregation.to_dict() if self.aggregation else None,
            "group_by": list(self.group_by),
            "output_columns": list(self.output_columns),
            "limit": self.limit,
            "confidence": round(self.confidence, 3),
            "usable": self.usable,
            "fallback_reason": self.fallback_reason,
            "notes": list(self.notes),
            "planner_llm_calls": self.llm_calls,
        }

    def render_for_prompt(self) -> str:
        """Compact plan text injected into the SQL-generation prompt."""
        lines = [
            f"intent: {self.intent}; primary table: {self.primary_table}; "
            f"confidence: {self.confidence:.2f}",
        ]
        if self.concepts:
            lines.append(f"business concepts resolved: {', '.join(self.concepts)}")
        lines.append(f"tables (in join order): {', '.join(self.tables)}")
        for join in self.joins:
            lines.append(f"join: {join.sql_fragment()}")
        for flt in self.filters:
            lines.append(
                f"required filter [{flt.provenance}]: {flt.sql_fragment()}"
                + (f"  ({flt.concept})" if flt.concept else "")
            )
        if self.aggregation:
            lines.append(f"aggregation: {self.aggregation.sql_fragment()}")
        if self.group_by:
            lines.append(f"group by: {', '.join(self.group_by)}")
        if self.output_columns:
            lines.append(f"output columns: {', '.join(self.output_columns)}")
        if self.limit:
            lines.append(f"limit: {self.limit}")
        for note in self.notes:
            lines.append(f"note: {note}")
        return "\n".join(lines)


def _literal(value: object) -> str:
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, (int, float)):
        return str(value)
    return "'" + str(value).replace("'", "''") + "'"


# ---------------------------------------------------------------------------
# Business concepts (reusable definitions, composed — not per-question SQL)
# ---------------------------------------------------------------------------
@dataclass
class _Concept:
    name: str
    aliases: list[str]
    definition_term: str
    tables: list[str]  # required tables, primary first
    filters: list[PlanFilter] = field(default_factory=list)
    metric: tuple[str, str] | None = None  # (table, column) for totals
    suppresses: tuple[str, ...] = ()
    # Alternative trigger: every group must have a word present, in any
    # order ("total amount of all invoices" = invoice + total/amount).
    trigger_groups: tuple[tuple[str, ...], ...] = ()


def _f(table: str, column: str, value: object, concept: str,
       provenance: str = CONFIRMED, operator: str = "=") -> PlanFilter:
    return PlanFilter(table, column, operator, value, concept, provenance)


# Ordered most-specific first; `suppresses` stops a general concept from
# double-applying when a specific one already covers it.
_CONCEPTS: list[_Concept] = [
    _Concept(
        "unassigned_shift",
        ["unassigned shift", "unassigned shifts", "shift with no guard",
         "shifts with no guard", "shift without a guard",
         "shifts without a guard", "no guard assigned",
         "shifts have no guard", "shift has no guard",
         "shifts with nobody assigned", "empty shift", "empty shifts"],
        "deployed guard", ["shifts", "shift_assignments"],
        suppresses=("guard", "active_guard", "deployed"),
    ),
    _Concept(
        "unassigned_person",
        ["unassigned guard", "unassigned guards", "guards with no shift",
         "guard with no shift", "guards without a shift",
         "employees with no shift", "not assigned to any shift",
         "no shift assigned"],
        "deployed guard", ["users", "shift_assignments"],
        suppresses=("deployed",),
    ),
    _Concept(
        "active_guard",
        ["active guard", "active guards"],
        "active guard", ["users"],
        [_f("users", "role_id", 3, "active guard"),
         _f("users", "status", 1, "active guard: still employed")],
        suppresses=("guard", "active_employee"),
    ),
    _Concept(
        "deployed",
        ["deployed", "deployment", "deployments", "on deployment"],
        "deployed guard", ["shift_assignments", "users"],
        [_f("shift_assignments", "status", "deployed", "deployed"),
         _f("users", "status", 1,
            "deployed counts only guards still employed")],
    ),
    _Concept(
        "former_employee",
        ["former employee", "former employees", "employees who left",
         "employee who has left", "employees who have left",
         "left the company", "has left", "have left", "inactive employee",
         "inactive employees", "inactive guard", "inactive guards"],
        "employee who has left", ["users"],
        [_f("users", "status", 0, "has left the company")],
        suppresses=("active_employee",),
    ),
    _Concept(
        "active_employee",
        ["active employee", "active employees", "current employees",
         "employees still working", "still employed", "still working",
         "kaam kar rahe", "kaam kar raha", "abhi kaam"],
        "employee still employed", ["users"],
        [_f("users", "status", 1, "still employed")],
    ),
    _Concept(
        "probation",
        ["probation", "on probation", "probationary"],
        "employment stage", ["users"],
        [_f("users", "employment_status", "probation",
            "employment stage only; never overrides users.status")],
    ),
    _Concept(
        "guard",
        ["guard", "guards", "security guard", "security guards"],
        "guard", ["users"],
        [_f("users", "role_id", 3, "guard")],
    ),
    _Concept(
        "active_site",
        ["active site", "active sites", "open site", "open sites"],
        "active site", ["sites"],
        [_f("sites", "status", "open", "active site", INFERRED)],
    ),
    _Concept(
        "active_customer",
        ["active customer", "active customers", "active client",
         "active clients", "unblocked customer", "unblocked customers"],
        "active customer", ["customers"],
        [_f("customers", "status", 1, "numeric status rule")],
    ),
    _Concept(
        "invoice_total",
        ["invoice total", "total invoiced", "invoice amount",
         "total invoice", "total invoices"],
        "invoice total", ["invoice_runs"], metric=("invoice_runs", "total_amount"),
        trigger_groups=(("invoice", "invoices"), ("total", "amount", "sum")),
    ),
    _Concept(
        "payroll_total",
        ["payroll total", "total payroll", "net payroll", "total salary",
         "total salaries", "total net payroll"],
        "payroll total", ["payroll_runs"], metric=("payroll_runs", "total_net"),
        trigger_groups=(("payroll", "salary", "salaries"),
                        ("total", "net", "sum", "amount")),
    ),
    _Concept(
        "leave_balance",
        ["leave balance", "leave balances", "remaining leave",
         "chhuti balance"],
        "leave balance", ["leave_balances", "leave_types"],
        metric=("leave_balances", "balance_days"),
    ),
]

# Entity nouns for the generic numeric-status rule and group-by dimensions.
_ENTITY_TABLES: dict[str, str] = {
    "customer": "customers", "customers": "customers",
    "client": "customers", "clients": "customers",
    "site": "sites", "sites": "sites",
    "shift": "shifts", "shifts": "shifts",
    "employee": "users", "employees": "users", "staff": "users",
    "guard": "users", "guards": "users",
    "role": "roles", "roles": "roles",
    "vendor": "vendors", "vendors": "vendors",
    "vehicle": "fleet_vehicles", "vehicles": "fleet_vehicles",
}

# Group-by dimension noun -> (table, column). The column is the human
# label for the dimension; the join to it is found via the FK graph.
_DIMENSIONS: dict[str, tuple[str, str]] = {
    "role": ("roles", "name"),
    "site": ("sites", "name"),
    "customer": ("customers", "name"),
    "client": ("customers", "name"),
    "shift": ("shifts", "name"),
    "vendor": ("vendors", "name"),
    "department": ("users", "department"),
    "designation": ("users", "designation"),
    "leave type": ("leave_types", "code"),
    "status": ("", "status"),  # resolved against the primary table
    "month": ("", ""),  # temporal grouping: noted, column chosen by LLM
}

_COUNT_CUES = ("how many", "kitne", "kitni", "kitna", "count", "number of",
               "total number", "kul kitne")
_SUM_CUES = ("total", "sum", "kul")
_AVG_CUES = ("average", "avg", "mean")
_MAX_CUES = ("maximum", "highest", "largest", "max")
_MIN_CUES = ("minimum", "lowest", "smallest", "min")
_GROUP_CUES = ("by", "per", "each", "wise", "breakdown")


def _contains_phrase(text: str, phrase: str) -> bool:
    return re.search(rf"\b{re.escape(phrase)}\b", text) is not None


def _singular(token: str) -> str:
    return token[:-1] if len(token) > 3 and token.endswith("s") else token


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9_]+", text.lower())


# ---------------------------------------------------------------------------
# Planner
# ---------------------------------------------------------------------------
class SemanticPlanner:
    def __init__(self, catalog: Catalog | None = None) -> None:
        self.catalog = catalog or load_catalog()

    # -- catalog helpers (permission-filtered) ---------------------------
    def _accessible(self, role: Role, table: str) -> bool:
        return self.catalog.role_can_access_table(role, table)

    def _visible(self, role: Role, table: str) -> set[str]:
        return {c.name for c in self.catalog.visible_columns(role, table)}

    def _score_all_tables(self, question: str, role: Role) -> dict[str, float]:
        """Score EVERY table the role may access (the global step the old
        linking-only path skipped): table-name overlap, visible-column
        overlap, and EN+RU business synonyms. Inaccessible tables and
        sensitive columns contribute nothing."""
        tokens = {_singular(t) for t in _tokens(question)}
        scores: dict[str, float] = {}
        for name in self.catalog.table_names():
            if not self._accessible(role, name):
                continue
            score = 0.0
            parts = {_singular(p) for p in name.split("_")}
            score += 3.0 * len(parts & tokens)
            col_tokens: set[str] = set()
            for col in self.catalog.visible_columns(role, name):
                col_tokens |= {
                    _singular(p) for p in col.name.split("_")
                } - _GENERIC_COLUMN_TOKENS
            score += min(3.0, 0.5 * len(col_tokens & tokens))
            if score:
                scores[name] = score
        for token in _tokens(question):
            for table in TERM_TABLE_SYNONYMS.get(token, []):
                if self._accessible(role, table):
                    scores[table] = scores.get(table, 0.0) + 4.0
        return scores

    def _join_edges(self, role: Role) -> list[tuple[str, str, str, str]]:
        """FK edges usable by this role (both ends accessible, both
        columns visible — sensitive columns never join)."""
        edges = []
        for a, col_a, b, col_b in self.catalog.join_edges():
            if a == b:
                continue  # self-reference (e.g. reports_to) never a plan join
            if not (self._accessible(role, a) and self._accessible(role, b)):
                continue
            if col_a in self._visible(role, a) and col_b in self._visible(role, b):
                edges.append((a, col_a, b, col_b))
        return edges

    def _shortest_path(
        self, role: Role, start: str, goals: set[str],
        scores: dict[str, float],
    ) -> list[tuple[str, str, str, str]] | None:
        """Best FK path from `start` to any goal table (max 4 edges).

        Plain shortest-path is not enough: several 2-edge bridges often
        exist and only one is semantically right. A deployed guard's
        site runs assignments -> shifts -> sites (a hierarchy: shifts
        is child of sites, parent of assignments), NOT through
        attendance_records or user_sites, which are FK-children of both
        neighbours — joining through them would silently filter to
        rows that happen to have attendance/access records. Path cost
        therefore combines length, table relevance, person-reference
        FK penalties, event/junction-table penalties, and that
        child-of-both-neighbours grain penalty.
        """
        if start in goals:
            return []
        edges = self._join_edges(role)
        adjacency: dict[str, list[tuple[str, str, str]]] = {}
        child_of: set[tuple[str, str]] = set()  # (child, parent)
        for a, col_a, b, col_b in edges:
            adjacency.setdefault(a, []).append((b, col_a, col_b))
            adjacency.setdefault(b, []).append((a, col_b, col_a))
            child_of.add((a, b))  # a holds the FK to b
        if start not in adjacency:
            return None

        def step_cost(table: str, nxt: str, col_here: str,
                      col_next: str) -> float:
            step = 1.0 + max(0.0, 2.0 - scores.get(nxt, 0.0) / 4.0)
            # Person-reference FKs (reported_by, decided_by, approver)
            # are not structural join paths.
            if col_here.endswith("_by") or col_next.endswith("_by") \
                    or "approver" in col_here or "approver" in col_next:
                step += 3.0
            # A FK to users through a role-named column (hired_user_id,
            # current_approver_user_id) is a person-role reference, not
            # the structural user link (plain user_id).
            if {col_here, col_next} != {"user_id"} and (
                    col_here.endswith("_user_id")
                    or col_next.endswith("_user_id")):
                step += 2.0
            # Event/log tables are poor bridges unless actually scored.
            if scores.get(nxt, 0.0) < 6.0 and any(
                    marker in nxt for marker in
                    ("incident", "_log", "history", "_event", "scan",
                     "audit")):
                step += 1.5
            # Pure mapping/junction tables (user_sites,
            # role_permissions) describe access lists, not facts.
            info = self.catalog.table(nxt)
            if info is not None and scores.get(nxt, 0.0) < 6.0:
                cols = info.column_names()
                id_cols = [c for c in cols if c.endswith("_id")]
                if cols and len(id_cols) >= max(2, len(cols) - 3):
                    step += 1.0
            return step

        best: tuple[float, list[tuple[str, str, str, str]]] | None = None

        def visit(table: str, path: list[tuple[str, str, str, str]],
                  cost: float, seen: set[str]) -> None:
            nonlocal best
            if best is not None and cost >= best[0]:
                return
            if path and table in goals:
                # Grain penalty for intermediates that are FK-children
                # of both neighbours (attendance between assignments
                # and sites; user_sites between users and sites).
                total = cost
                tables_on_path = [path[0][0]] + [e[2] for e in path]
                for i in range(1, len(tables_on_path) - 1):
                    mid = tables_on_path[i]
                    if (mid, tables_on_path[i - 1]) in child_of and \
                            (mid, tables_on_path[i + 1]) in child_of:
                        total += 2.5
                if best is None or total < best[0]:
                    best = (total, list(path))
                return
            if len(path) >= 4:
                return
            for nxt, col_here, col_next in adjacency.get(table, []):
                if nxt in seen:
                    continue
                visit(nxt, path + [(table, col_here, nxt, col_next)],
                      cost + step_cost(table, nxt, col_here, col_next),
                      seen | {nxt})

        visit(start, [], 0.0, {start})
        return best[1] if best else None

    # -- main entry -------------------------------------------------------
    def plan(
        self, question: str, role: Role,
        business_user_id: int | None = None,
    ) -> SemanticPlan:
        text = " " + re.sub(r"\s+", " ", question.lower().strip()) + " "
        plan = SemanticPlan()
        scores = self._score_all_tables(question, role)
        plan.candidate_scores = dict(
            sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:10]
        )

        # 1. Resolve business concepts (specific suppresses general).
        matched: list[_Concept] = []
        suppressed: set[str] = set()
        for concept in _CONCEPTS:
            if concept.name in suppressed:
                continue
            alias_hit = any(
                _contains_phrase(text, alias) for alias in concept.aliases)
            group_hit = bool(concept.trigger_groups) and all(
                any(_contains_phrase(text, w) for w in group)
                for group in concept.trigger_groups)
            if alias_hit or group_hit:
                matched.append(concept)
                suppressed |= set(concept.suppresses)
        plan.concepts = [c.name for c in matched]
        plan.definition_terms = list(dict.fromkeys(
            c.definition_term for c in matched
        ))

        required: list[str] = []
        for concept in matched:
            for table in concept.tables:
                if table not in required:
                    required.append(table)

        # A required table outside the role's access: never leak it into
        # the plan/prompt — fall back to the linking-only path, whose
        # role gate decides denial vs. a narrower answer.
        if any(not self._accessible(role, t) for t in required):
            plan.fallback_reason = (
                "a table required by the resolved business concept is "
                "outside this role's access"
            )
            plan.confidence = 0.3
            return plan

        # 2. Intent + aggregation/group-by cues.
        group_dimension = self._group_dimension(text)
        plan.intent, agg_function = self._intent(text, group_dimension)
        if group_dimension and group_dimension[0]:
            dim_table = group_dimension[0]
            if self._accessible(role, dim_table) and dim_table not in required:
                required.append(dim_table)

        # 3. Primary table + strong optional tables from global scoring.
        dim_table = group_dimension[0] if group_dimension else None
        primary = self._primary_table(matched, required, scores, dim_table)
        if primary is None:
            plan.fallback_reason = "no candidate table scored for this question"
            plan.confidence = 0.0
            return plan
        plan.primary_table = primary
        if primary not in required:
            required.insert(0, primary)
        # Entity nouns explicitly named in the question (the customer of
        # a site, guards deployed at a site) are required tables even
        # when no concept mentions them; the FK path then bridges them.
        for noun, table in _ENTITY_TABLES.items():
            if table in required or not _contains_phrase(text, noun):
                continue
            if any(c.name == "unassigned_shift" for c in matched) \
                    and table == "users":
                continue  # "no guard assigned": guard is the absence
            if self._accessible(role, table) and scores.get(table, 0) >= 7.0:
                required.append(table)
        optional = self._optional_tables(required, scores, role, text)

        # 4. Connect required + optional tables through the FK graph.
        ordered = [primary] + [t for t in required if t != primary] + optional
        tables, joins, unconnected = self._connect(role, ordered, scores, matched)
        if unconnected:
            plan.notes.append(
                "some candidate tables have no join path within this "
                "role's access and were left to schema linking"
            )
        if len(tables) > MAX_PLAN_TABLES:
            plan.fallback_reason = (
                f"plan needs {len(tables)} tables (max {MAX_PLAN_TABLES})"
            )
            plan.confidence = 0.4
            return plan
        plan.tables = tables
        plan.joins = joins

        # 5. Filters: concepts first, then generic rules.
        filters: list[PlanFilter] = []
        for concept in matched:
            filters.extend(concept.filters)
        filters.extend(self._anti_join_filters(matched))
        filters.extend(self._numeric_status_filters(text, matched))
        filters.extend(self._status_value_filters(text, tables))
        filters.extend(self._leave_type_filter(text, tables))
        date_filter, date_note = self._date_filter(text, primary, role)
        if date_filter:
            filters.append(date_filter)
        if date_note:
            plan.notes.append(date_note)
        filters.extend(self._guard_scope_filters(
            role, tables, business_user_id, plan))
        plan.filters = self._dedupe_filters(role, filters, plan)

        # A metric question ("leave balance kitni hai") is a detail
        # lookup, not a count, unless it explicitly asks how many.
        if agg_function == "count" and any(c.metric for c in matched) \
                and not any(_contains_phrase(text, cue) for cue in
                            ("how many", "count", "number of")):
            agg_function = None
            if plan.intent == "count":
                plan.intent = "detail"

        # 6. Aggregation + group-by + output hints.
        plan.aggregation = self._aggregation(
            text, agg_function, matched, primary, tables, role, plan)
        if group_dimension:
            dim_table, dim_col = group_dimension
            if dim_table and dim_table in tables:
                plan.group_by = [f"{dim_table}.{dim_col}"]
            elif dim_col == "status" and "status" in self._visible(role, primary):
                if f"{primary}.status" not in SYNTHETIC_STATUS_COLUMNS:
                    plan.group_by = [f"{primary}.status"]
                else:
                    plan.notes.append(
                        "status values for the primary table are synthetic "
                        "placeholders; do not group or filter by them")
            elif dim_col == "" :
                plan.notes.append("grouping is by month; bucket the date column")
        if plan.aggregation and plan.aggregation.function in ("sum", "avg") \
                and plan.aggregation.table and plan.group_by:
            children = [
                t for t in tables if t != plan.aggregation.table and any(
                    a == t and b == plan.aggregation.table
                    for a, _ca, b, _cb in self.catalog.join_edges())
            ]
            if children:
                plan.notes.append(
                    f"grain warning: {plan.aggregation.table}."
                    f"{plan.aggregation.column} is a header-level total; "
                    f"joining {', '.join(children)} before summing would "
                    "duplicate it per child row — sum a line-level "
                    "column or aggregate before joining")
        plan.output_columns = self._output_columns(plan, role)
        top = re.search(r"\btop\s+(\d{1,3})\b", text)
        if top:
            plan.limit = int(top.group(1))

        # 7. Semantic guardrail notes.
        if "users" in tables:
            plan.notes.append(
                "users.status decides still-employed (1) vs has-left (0); "
                "users.employment_status is the stage only (probation/"
                "active both mean working) and must never override "
                "users.status")
        if any(f.column == "status" and isinstance(f.value, int)
               for f in plan.filters):
            plan.notes.append(
                "numeric status rule: 1 = active/unblocked, "
                "0 = inactive/blocked")
        unresolved_negation = bool(
            re.search(r"\b(not|never|without)\b", text)) and not any(
            c.name.startswith("unassigned") for c in matched)
        if unresolved_negation:
            # A positive concept filter plus an unresolved "not" would
            # invert the meaning ("guards not deployed"): fall back to
            # the linking-only path rather than plan the opposite.
            plan.notes.append(
                "question contains a negation the planner did not "
                "resolve into a filter")

        # 8. Confidence.
        plan.confidence = self._confidence(
            plan, matched, scores, unconnected)
        if unresolved_negation:
            plan.confidence = min(plan.confidence, 0.4)
            plan.fallback_reason = "unresolved negation in question"
        plan.usable = plan.confidence >= CONFIDENCE_THRESHOLD and bool(tables)
        if not plan.usable and plan.fallback_reason is None:
            plan.fallback_reason = (
                f"planner confidence {plan.confidence:.2f} below "
                f"threshold {CONFIDENCE_THRESHOLD}"
            )
        return plan

    # -- pieces ------------------------------------------------------------
    def _primary_table(self, matched, required, scores,
                       dim_table=None) -> str | None:
        # A metric concept's table carries the answer (leave balance,
        # invoice total); otherwise the first concept's primary table.
        for concept in matched:
            if concept.metric:
                return concept.metric[0]
        for concept in matched:
            if concept.tables:
                return concept.tables[0]
        if scores:
            # The group-by dimension is never the counted entity when
            # another candidate exists ("employee count by role" counts
            # users, grouped by roles).
            candidates = {t: s for t, s in scores.items() if t != dim_table}
            pool = candidates or scores
            top_table, top_score = max(pool.items(), key=lambda kv: kv[1])
            if top_score >= 3.0:
                return top_table
        return required[0] if required else None

    def _optional_tables(self, required, scores, role, text="") -> list[str]:
        """Strongly-scored non-required tables that are FK-adjacent to the
        required set (e.g. the customer of a site). Weak or disconnected
        tables stay out of the plan; schema linking still supplements."""
        if not scores:
            return []
        top = max(scores.values())
        neighbours: set[str] = set()
        for a, _ca, b, _cb in self._join_edges(role):
            if a in required:
                neighbours.add(b)
            if b in required:
                neighbours.add(a)
        optional = []
        for table, score in sorted(scores.items(), key=lambda kv: -kv[1]):
            if table in required or table not in neighbours:
                continue
            # Every part of the table name must be named in the question:
            # "customer" pulls in customers, but "invoice" alone must not
            # pull in invoice_lines next to invoice_runs (a needless join
            # there would duplicate SUMs over invoice_runs).
            parts = {_singular(p) for p in table.split("_")}
            tokens = {_singular(t) for t in _tokens(text)}
            if score >= max(6.0, top - 2.0) and parts <= tokens:
                optional.append(table)
        return optional[:2]

    def _connect(self, role, ordered, scores, matched):
        """Join every ordered table into one connected component via
        shortest FK paths; intermediate tables join the plan."""
        tables: list[str] = []
        joins: list[PlanJoin] = []
        unconnected: list[str] = []
        anti = self._anti_join(matched)
        for table in ordered:
            if table in tables:
                continue
            if not tables:
                tables.append(table)
                continue
            if anti and {anti.left_table, anti.right_table} <= set(tables + [table]) \
                    and table in (anti.left_table, anti.right_table):
                tables.append(table)
                if anti not in joins:
                    joins.append(anti)
                continue
            path = self._shortest_path(role, table, set(tables), scores)
            if path is None:
                unconnected.append(table)
                continue
            # Path runs new-table -> existing component; emit joins in
            # reverse so each JOIN names the table being added.
            for left, col_left, right, col_right in reversed(path):
                join = PlanJoin(right, col_right, left, col_left,
                                reason="FK join path")
                if join not in joins and not any(
                    {j.left_table, j.right_table} == {left, right}
                    and j.join_type == "left_anti" for j in joins
                ):
                    joins.append(join)
                for t in (right, left):
                    if t not in tables:
                        tables.append(t)
            if table not in tables:
                tables.append(table)
        # Order: primary first, then join-discovery order (already so).
        return tables, joins, unconnected

    def _anti_join(self, matched) -> PlanJoin | None:
        names = {c.name for c in matched}
        if "unassigned_shift" in names:
            return PlanJoin("shifts", "shift_id",
                            "shift_assignments", "shift_id",
                            join_type="left_anti",
                            reason="unassigned shift: no assignment row")
        if "unassigned_person" in names:
            return PlanJoin("users", "user_id",
                            "shift_assignments", "user_id",
                            join_type="left_anti",
                            reason="unassigned person: no assignment row")
        return None

    def _anti_join_filters(self, matched) -> list[PlanFilter]:
        names = {c.name for c in matched}
        if names & {"unassigned_shift", "unassigned_person"}:
            return [_f("shift_assignments", "shift_assignment_id", None,
                       "anti-join: no matching assignment",
                       operator="IS NULL")]
        return []

    def _intent(self, text, group_dimension) -> tuple[str, str | None]:
        def has(cues) -> bool:
            return any(_contains_phrase(text, c) for c in cues)
        agg = None
        if has(_AVG_CUES):
            agg = "avg"
        elif has(_MAX_CUES):
            agg = "max"
        elif has(_MIN_CUES):
            agg = "min"
        elif has(_SUM_CUES) and not has(_COUNT_CUES):
            agg = "sum"
        elif has(_COUNT_CUES):
            agg = "count"
        if group_dimension:
            return "aggregate", agg or "count"
        if agg == "count":
            return "count", agg
        if agg:
            return "aggregate", agg
        if any(_contains_phrase(text, c)
               for c in ("compare", "comparison", "versus", "vs")):
            return "comparison", None
        if any(_contains_phrase(text, c)
               for c in ("list", "show", "which", "who", "all", "names")):
            return "list", None
        return "detail", None

    def _group_dimension(self, text) -> tuple[str, str] | None:
        for cue in _GROUP_CUES:
            for noun, dim in sorted(_DIMENSIONS.items(),
                                    key=lambda kv: -len(kv[0])):
                if _contains_phrase(text, f"{cue} {noun}") or \
                        _contains_phrase(text, f"{cue} {noun}s"):
                    return dim
        return None

    def _numeric_status_filters(self, text, matched) -> list[PlanFilter]:
        """Generic numeric status rule: active/inactive/blocked/unblocked
        + entity noun, for tables whose status vocabulary is numeric
        1/0. String-status tables (sites.status='open') are NOT forced
        through this rule."""
        covered = {c.name for c in matched}
        out: list[PlanFilter] = []
        for adjective, value in (("inactive", 0), ("blocked", 0),
                                 ("unblocked", 1), ("active", 1)):
            for noun, table in _ENTITY_TABLES.items():
                if not _contains_phrase(text, f"{adjective} {noun}"):
                    continue
                vocab = STATUS_VOCABULARIES.get(f"{table}.status")
                if not vocab or vocab["values"] != [0, 1]:
                    continue
                if table == "users" and covered & {
                        "active_guard", "active_employee", "former_employee"}:
                    continue  # concept already set users.status
                if table == "customers" and "active_customer" in covered:
                    continue
                out.append(_f(table, "status", value,
                              f"numeric status rule ({adjective})"))
        return out

    def _status_value_filters(self, text, tables) -> list[PlanFilter]:
        """Vocabulary status values named in the question (pending leave,
        approved attendance, finalized payroll...) for plan tables.
        Synthetic placeholder statuses are never filtered on."""
        out: list[PlanFilter] = []
        for key, vocab in STATUS_VOCABULARIES.items():
            table, column = key.split(".")
            if table not in tables or column != "status":
                continue
            if key in SYNTHETIC_STATUS_COLUMNS:
                continue
            for value in vocab["values"]:
                if isinstance(value, str) and _contains_phrase(text, value):
                    # 'open'/'active' are too ambiguous without the entity
                    # already resolved by a concept; concepts cover them.
                    if value in ("open", "active", "published"):
                        continue
                    out.append(_f(table, column, value,
                                  f"status vocabulary ({value})",
                                  vocab["provenance"]))
        return out

    def _leave_type_filter(self, text, tables) -> list[PlanFilter]:
        if "leave_types" not in tables and "leave_balances" not in tables \
                and "leave_requests" not in tables:
            return []
        for code in ("annual", "sick", "unpaid"):
            if _contains_phrase(text, code) and "leave" in text:
                if "leave_types" in tables:
                    return [_f("leave_types", "code", code,
                               "leave type", INFERRED)]
        return []

    def _date_filter(self, text, primary, role):
        """Explicit month/year in the question -> BETWEEN on the primary
        table's most plausible date column. Relative periods are noted,
        not guessed."""
        month = next((m for name, m in _MONTHS.items()
                      if _contains_phrase(text, name)), None)
        year_match = re.search(r"\b(20\d{2})\b", text)
        if re.search(r"\b(last|this|next) (month|year|week)\b", text):
            return None, ("relative date period mentioned; resolve it "
                          "against the reference date in SQL")
        if not year_match:
            return None, None
        year = int(year_match.group(1))
        visible = self._visible(role, primary)
        if "year" in visible and month is None:
            return _f(primary, "year", year, "explicit year", INFERRED), None
        date_col = self._date_column(primary, visible)
        if date_col is None:
            return None, "explicit date mentioned but no date column resolved"
        if month:
            last = calendar.monthrange(year, month)[1]
            lo, hi = f"{year}-{month:02d}-01", f"{year}-{month:02d}-{last:02d}"
        else:
            lo, hi = f"{year}-01-01", f"{year}-12-31"
        return _f(primary, date_col, (lo, hi), "explicit date range",
                  INFERRED, operator="BETWEEN"), None

    @staticmethod
    def _date_column(table: str, visible: set[str]) -> str | None:
        for preferred in ("work_date", "starts_on", "period_start",
                          "starts_at", "hired_at", "created_at"):
            if preferred in visible:
                return preferred
        dated = sorted(c for c in visible if c.endswith("_date"))
        return dated[0] if dated else None

    def _guard_scope_filters(self, role, tables, business_user_id, plan):
        if role != Role.guard:
            return []
        own = [t for t in tables if t in OWN_ROW_TABLES]
        if not own:
            return []
        if business_user_id is None:
            plan.notes.append(
                "guard caller is not linked to a business user; "
                "personal-record rows cannot be scoped")
            return []
        return [
            _f(t, "user_id", business_user_id,
               "guard row scope: own records only")
            for t in own
        ]

    def _dedupe_filters(self, role, filters, plan) -> list[PlanFilter]:
        """Drop duplicates/conflicts and anything referencing a column
        the role cannot see (sensitive columns never enter a plan)."""
        out: list[PlanFilter] = []
        seen: dict[tuple[str, str, str], PlanFilter] = {}
        for flt in filters:
            if flt.column not in self._visible(role, flt.table):
                plan.notes.append(
                    "a resolved filter referenced a column outside this "
                    "role's visible schema and was dropped")
                continue
            key = (flt.table, flt.column, flt.operator)
            if key in seen:
                if seen[key].value != flt.value:
                    plan.notes.append(
                        f"conflicting filters on {flt.table}.{flt.column}; "
                        "kept the first (concept) filter")
                continue
            seen[key] = flt
            out.append(flt)
        return out

    def _aggregation(self, text, agg_function, matched, primary, tables,
                     role, plan) -> AggregationIntent | None:
        if agg_function is None:
            # A metric concept without an explicit total cue still tells
            # SQL generation which column carries the answer.
            for concept in matched:
                if concept.metric:
                    plan.notes.append(
                        f"metric column: {concept.metric[0]}."
                        f"{concept.metric[1]}")
            return None
        if agg_function == "count":
            # Counting people through a one-to-many join must count
            # distinct people, not joined rows (deployed guards etc.).
            people_concept = any(
                c.name in ("guard", "active_guard", "active_employee",
                           "former_employee", "deployed")
                for c in matched)
            many_side = [
                t for t in tables if t != "users" and any(
                    a == t and b == "users"
                    for a, _ca, b, _cb in self.catalog.join_edges())
            ]
            if people_concept and "users" in tables and many_side:
                return AggregationIntent("count", "users", "user_id",
                                         distinct=True)
            return AggregationIntent("count")
        # sum/avg/min/max need a metric column.
        for concept in matched:
            if concept.metric and concept.metric[0] in tables:
                table, column = concept.metric
                if column in self._visible(role, table):
                    return AggregationIntent(agg_function, table, column)
        metric = self._metric_column(text, tables, role)
        if metric:
            return AggregationIntent(agg_function, metric[0], metric[1])
        plan.notes.append(
            "aggregation requested but no metric column resolved; "
            "choose it from the schema")
        return AggregationIntent(agg_function)

    def _metric_column(self, text, tables, role) -> tuple[str, str] | None:
        """Best visible numeric column whose name tokens the question
        mentions (total_amount, balance_days, days, ...)."""
        tokens = {_singular(t) for t in _tokens(text)}
        best: tuple[float, str, str] | None = None
        for table in tables:
            info = self.catalog.table(table)
            if info is None:
                continue
            visible = self._visible(role, table)
            for col in info.columns:
                if col.name not in visible:
                    continue
                if not re.search(r"int|decimal|float|double|numeric",
                                 col.type.lower()):
                    continue
                if col.name.endswith("_id"):
                    continue  # identifiers are never the metric
                parts = {_singular(p) for p in col.name.split("_")} \
                    - _GENERIC_COLUMN_TOKENS - {"total"}
                overlap = len(parts & tokens)
                if parts & {"amount", "balance", "net", "gross", "days"}:
                    overlap += 0.5
                if overlap and (best is None or overlap > best[0]):
                    best = (float(overlap), table, col.name)
        return (best[1], best[2]) if best else None

    def _output_columns(self, plan, role) -> list[str]:
        out: list[str] = []
        out.extend(plan.group_by)
        if plan.aggregation and plan.aggregation.column \
                and plan.aggregation.function != "count":
            col = f"{plan.aggregation.table}.{plan.aggregation.column}"
            if col not in out:
                out.append(col)
        if plan.intent in ("list", "detail") and plan.primary_table:
            visible = self._visible(role, plan.primary_table)
            if "name" in visible:
                out.append(f"{plan.primary_table}.name")
            if "status" in visible and plan.primary_table in (
                    "sites", "customers", "shifts"):
                out.append(f"{plan.primary_table}.status")
        # Final safety: only visible columns, ever.
        safe = []
        for item in out:
            table, _, column = item.partition(".")
            if column in self._visible(role, table) and item not in safe:
                safe.append(item)
        return safe

    def _confidence(self, plan, matched, scores, unconnected) -> float:
        confidence = 0.35
        if matched:
            confidence += 0.25
        top = max(scores.values(), default=0.0)
        confidence += min(0.25, top / 40.0)
        if plan.tables and not unconnected:
            confidence += 0.10
        if plan.aggregation or plan.group_by:
            confidence += 0.05
        # Ambiguity: a near-tied table that is not in the plan and not
        # FK-adjacent to it suggests the question may mean something else.
        if scores and plan.primary_table:
            rivals = [
                (t, s) for t, s in scores.items()
                if t not in plan.tables and s >= top - 1.0 and s >= 6.0
            ]
            if rivals and not matched:
                confidence -= 0.15
                plan.notes.append(
                    "another table scored almost as strongly; verify the "
                    "primary table matches the question")
        confidence -= 0.05 * min(3, len(plan.notes))
        return max(0.0, min(0.98, confidence))


def plan_query(
    question: str, role: Role, catalog: Catalog | None = None,
    business_user_id: int | None = None,
) -> SemanticPlan:
    """Plan one question. Never raises for ordinary input: on any
    planner failure it returns an unusable plan so the caller falls
    back to schema linking alone."""
    try:
        return SemanticPlanner(catalog).plan(question, role, business_user_id)
    except Exception as exc:  # noqa: BLE001 - planner must never break ask()
        return SemanticPlan(
            usable=False, confidence=0.0,
            fallback_reason=f"planner failed: {type(exc).__name__}",
        )
