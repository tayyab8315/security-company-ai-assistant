"""SQL semantic verification (P3, 2026-12-29).

Deterministic AST verification that generated SQL actually MEANS what
the (normalized) question + P1 semantic plan asked, run after the
SQLGlot safety validator and BEFORE execution. The safety validator
answers "is this SQL allowed?"; this module answers "is this SQL the
question that was asked?" — required filters present with correct
values, confirmed status semantics, aggregation intent, join path /
fan-out grain, group-by shape, date/number filters grounded in the
question, anti-joins for unassigned/not-deployed, negation handling,
synthetic-status exclusion, sensitive columns and guard row scope.

Design rules:

- Deterministic SQLGlot AST checks only, zero LLM calls. An LLM judge
  would spend the binding free-tier quota on every query and is
  nondeterministic; the plan + confirmed definitions already encode
  the semantics to check against, so a judge adds cost without a
  stronger oracle. (Quota-safe by construction.)
- General only: checks compose from the plan, the confirmed business
  definitions and question cues. No per-question hardcoded SQL.
- Equivalent SQL forms pass: ``IN (1)`` for ``= 1``, ``<> 0`` for the
  numeric status rule, ``>= lo AND < next-month`` / ``YEAR()+MONTH()``
  for a month BETWEEN, ``NOT EXISTS`` / ``NOT IN`` for an anti-join.
- A mismatch is never executed: the engine feeds the specific issues
  back into the existing bounded self-correction loop (<= 2 retries);
  if it still mismatches, the request fails honestly instead of
  returning a wrong answer. Terminal issues (sensitive columns, a
  guard account that cannot be row-scoped) deny immediately.
- When the P1 plan is not usable (fallback path), plan-shaped checks
  are skipped — the plan may encode the opposite of a negation — but
  question-grounded checks (status semantics, negation/anti-join,
  aggregation cue, synthetic status, date/number grounding, guard
  scope, fan-out) still run.
"""
from __future__ import annotations

import calendar
import re
from dataclasses import dataclass, field
from datetime import date, timedelta

import sqlglot
from sqlglot import exp

from app.auth.permissions import load_catalog_index
from app.database.models import Role
from app.schema_catalog.service import Catalog, load_catalog
from app.semantic_layer.definitions import (
    STATUS_VOCABULARIES,
    SYNTHETIC_STATUS_COLUMNS,
)
from app.text_to_sql.planner import OWN_ROW_TABLES, PlanFilter, SemanticPlan

_MONTHS = {name.lower(): i for i, name in enumerate(calendar.month_name) if name}
_MONTHS.update({name.lower(): i for i, name in enumerate(calendar.month_abbr) if name})


@dataclass
class SemanticIssue:
    code: str
    message: str
    terminal: bool = False  # deny immediately; correction cannot fix it

    def to_dict(self) -> dict:
        return {"code": self.code, "message": self.message,
                "terminal": self.terminal}


@dataclass
class SemanticVerification:
    ok: bool
    issues: list[SemanticIssue] = field(default_factory=list)
    checks: list[str] = field(default_factory=list)
    llm_calls: int = 0  # deterministic by design

    @property
    def terminal(self) -> bool:
        return any(i.terminal for i in self.issues)

    @property
    def feedback(self) -> str:
        """Specific correction feedback for the bounded retry loop."""
        return "; ".join(i.message for i in self.issues)

    def to_dict(self) -> dict:
        return {
            "ok": self.ok,
            "issues": [i.to_dict() for i in self.issues],
            "checks": list(self.checks),
            "semantic_verifier_llm_calls": self.llm_calls,
        }


@dataclass
class _Predicate:
    table: str | None
    column: str
    operator: str  # = != > >= < <= IN NOT_IN IS_NULL IS_NOT_NULL BETWEEN LIKE
    values: tuple = ()
    negated: bool = False
    func: str | None = None  # YEAR | MONTH wrapping the column


@dataclass
class _Aggregate:
    function: str  # count|sum|avg|min|max
    table: str | None
    column: str | None  # None => COUNT(*)
    distinct: bool = False
    in_subquery: bool = False


def _norm_value(value: object) -> object:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, float) and value == int(value):
        return int(value)
    if isinstance(value, str):
        text = value.strip().lower()
        if re.fullmatch(r"-?\d+", text):
            return int(text)
        return text
    return value


def _literal(node: exp.Expression) -> object | None:
    if isinstance(node, exp.Literal):
        return _norm_value(node.name)
    if isinstance(node, exp.Boolean):
        return 1 if node.this else 0
    if isinstance(node, exp.Neg):
        inner = _literal(node.this)
        return -inner if isinstance(inner, (int, float)) else None
    if isinstance(node, exp.Column) and not node.table \
            and node.name.lower() in ("true", "false"):
        return 1 if node.name.lower() == "true" else 0
    return None


class _SqlShape:
    """Resolved AST facts the checks consume (aliases -> real tables)."""

    def __init__(self, sql: str, catalog: Catalog) -> None:
        self.catalog = catalog
        self.tree = sqlglot.parse_one(sql, read="mysql")
        if self.tree is None:
            raise ValueError("unparseable SQL")
        self.ctes = {c.alias_or_name.lower()
                     for c in self.tree.find_all(exp.CTE)}
        self.alias_to_table: dict[str, str] = {}
        self.tables: list[str] = []
        for table in self.tree.find_all(exp.Table):
            name = table.name.lower()
            if not name or name in self.ctes:
                continue
            if name not in self.tables:
                self.tables.append(name)
            self.alias_to_table[name] = name
            if table.alias:
                self.alias_to_table[table.alias.lower()] = name
        root = self.tree.this if isinstance(self.tree, exp.With) else self.tree
        self.outer: exp.Expression = root
        self.predicates: list[_Predicate] = []
        self.join_equalities: list[tuple[str, str, str, str]] = []
        self.aggregates: list[_Aggregate] = []
        self._walk(self.tree, negated=False, depth=0)
        self.joins = list(self.tree.find_all(exp.Join))
        self.group_columns = self._group_columns()
        self.projections = self._projections()

    # -- column resolution -------------------------------------------------
    def resolve(self, col: exp.Column) -> tuple[str | None, str]:
        name = col.name.lower()
        qualifier = (col.table or "").lower()
        if qualifier:
            return self.alias_to_table.get(qualifier, qualifier), name
        carriers = [t for t in self.tables
                    if self.catalog.table(t) is not None
                    and self.catalog.table(t).has_column(name)]  # type: ignore[union-attr]
        if len(carriers) == 1:
            return carriers[0], name
        return None, name  # ambiguous or unknown: validator/execution owns it

    def carriers(self, column: str) -> list[str]:
        return [t for t in self.tables
                if self.catalog.table(t) is not None
                and self.catalog.table(t).has_column(column)]  # type: ignore[union-attr]

    # -- AST walk ------------------------------------------------------------
    def _walk(self, node: exp.Expression, negated: bool, depth: int,
              context_negated: bool = False) -> None:
        if isinstance(node, exp.Not):
            inner = node.this
            if isinstance(inner, (exp.Exists, exp.Subquery)):
                # NOT EXISTS (...): predicates inside keep their operator
                # but are context-negated (a deployed filter inside is
                # the anti-join condition, not a positive filter).
                self._walk(inner, negated, depth, context_negated=True)
            else:
                self._walk(inner, not negated, depth, context_negated)
            return
        if isinstance(node, (exp.Subquery, exp.Exists)):
            for child in node.iter_expressions():
                self._walk(child, negated, depth + 1, context_negated)
            return
        if isinstance(node, exp.CTE):
            self._walk(node.this, negated, depth + 1, context_negated)
            return
        comparison = (exp.EQ, exp.NEQ, exp.GT, exp.GTE, exp.LT, exp.LTE,
                      exp.In, exp.Is, exp.Between, exp.Like, exp.ILike)
        if isinstance(node, comparison):
            self._record_predicate(node, negated, context_negated)
            # Still descend: subqueries inside IN (...) carry tables/joins.
            for child in node.iter_expressions():
                if isinstance(child, (exp.Subquery, exp.Select)):
                    self._walk(child, negated, depth + 1, context_negated)
            return
        if isinstance(node, exp.AggFunc):
            self._record_aggregate(node, depth)
            return
        for child in node.iter_expressions():
            self._walk(child, negated, depth, context_negated)

    def _column_side(self, node: exp.Expression):
        """(table, column, func) if node is a column, optionally wrapped
        in YEAR()/MONTH()/DATE()."""
        func = None
        if isinstance(node, (exp.Year, exp.Month)):
            func = type(node).__name__.upper()
            inner = node.this
            if not isinstance(inner, exp.Column):
                # YEAR(CAST(col AS DATE)) / TsOrDsToDate wrappers.
                inner = inner.find(exp.Column) if inner else None
            node = inner
        elif isinstance(node, exp.Date):
            node = node.this
        if isinstance(node, exp.Column) and node.name != "*":
            table, column = self.resolve(node)
            return table, column, func
        return None

    def _record_predicate(self, node: exp.Expression, negated: bool,
                          context_negated: bool = False) -> None:
        if isinstance(node, exp.Between):
            side = self._column_side(node.this)
            lo, hi = _literal(node.args.get("low")), _literal(node.args.get("high"))  # type: ignore[arg-type]
            if side and lo is not None and hi is not None:
                self.predicates.append(_Predicate(
                    side[0], side[1], "BETWEEN", (lo, hi),
                    negated or context_negated, side[2]))
            return
        if isinstance(node, exp.Is):
            side = self._column_side(node.this)
            if side and isinstance(node.expression, exp.Null):
                self.predicates.append(_Predicate(
                    side[0], side[1],
                    "IS_NOT_NULL" if negated else "IS_NULL", (),
                    context_negated, side[2]))
            return
        if isinstance(node, exp.In):
            side = self._column_side(node.this)
            if not side:
                return
            values = tuple(v for v in (_literal(e) for e in node.expressions)
                           if v is not None)
            if values:
                self.predicates.append(_Predicate(
                    side[0], side[1], "NOT_IN" if negated else "IN",
                    values, context_negated, side[2]))
            return
        # Binary comparisons.
        left, right = node.this, node.expression
        op = {exp.EQ: "=", exp.NEQ: "!=", exp.GT: ">", exp.GTE: ">=",
              exp.LT: "<", exp.LTE: "<=", exp.Like: "LIKE",
              exp.ILike: "LIKE"}[type(node)]
        flip = {"=": "=", "!=": "!=", ">": "<", ">=": "<=", "<": ">",
                "<=": ">=", "LIKE": "LIKE"}
        if negated and op in ("=", "!="):
            op = "!=" if op == "=" else "="
            negated = False
        for col_node, lit_node, oper in ((left, right, op),
                                         (right, left, flip[op])):
            side = self._column_side(col_node)
            if not side:
                continue
            value = _literal(lit_node)
            if value is not None:
                self.predicates.append(_Predicate(
                    side[0], side[1], oper, (value,),
                    negated or context_negated, side[2]))
                return
            other = self._column_side(lit_node)
            if other and oper == "=" and side[0] and other[0]:
                self.join_equalities.append(
                    (side[0], side[1], other[0], other[1]))
                return

    def _record_aggregate(self, node: exp.AggFunc, depth: int) -> None:
        function = type(node).__name__.lower()
        if function not in ("count", "sum", "avg", "min", "max"):
            return
        arg = node.this
        distinct = isinstance(arg, exp.Distinct)
        if distinct:
            arg = arg.expressions[0] if arg.expressions else None
        if arg is None or isinstance(arg, exp.Star):
            self.aggregates.append(_Aggregate(
                function, None, None, distinct, depth > 0))
            return
        side = self._column_side(arg)
        if side:
            self.aggregates.append(_Aggregate(
                function, side[0], side[1], distinct, depth > 0))
        else:
            self.aggregates.append(_Aggregate(
                function, None, None, distinct, depth > 0))

    def _group_columns(self) -> list[tuple[str | None, str]]:
        group = self.outer.args.get("group") if isinstance(
            self.outer, exp.Select) else None
        out: list[tuple[str | None, str]] = []
        if not group:
            return out
        projections = self.outer.expressions  # type: ignore[attr-defined]
        for expr in group.expressions:
            if isinstance(expr, exp.Literal) and expr.name.isdigit():
                idx = int(expr.name) - 1
                if 0 <= idx < len(projections):
                    proj = projections[idx]
                    proj = proj.this if isinstance(proj, exp.Alias) else proj
                    if isinstance(proj, exp.Column):
                        out.append(self.resolve(proj))
                continue
            col = expr if isinstance(expr, exp.Column) else expr.find(exp.Column)
            if col is not None:
                out.append(self.resolve(col))
        return out

    def _projections(self) -> list[exp.Expression]:
        if not isinstance(self.outer, exp.Select):
            return []
        return [p.this if isinstance(p, exp.Alias) else p
                for p in self.outer.expressions]

    @property
    def outer_aggregates(self) -> list[_Aggregate]:
        return [a for a in self.aggregates if not a.in_subquery]

    @property
    def limit(self) -> int | None:
        if not isinstance(self.outer, exp.Select):
            return None
        limit = self.outer.args.get("limit")
        if limit is not None and limit.expression is not None:
            try:
                return int(limit.expression.name)
            except (TypeError, ValueError):
                return None
        return None

    @property
    def has_order_by(self) -> bool:
        return bool(isinstance(self.outer, exp.Select)
                    and self.outer.args.get("order"))

    @property
    def select_distinct(self) -> bool:
        return bool(isinstance(self.outer, exp.Select)
                    and self.outer.args.get("distinct"))

    def left_join_right_tables(self) -> list[str]:
        out = []
        for join in self.joins:
            if (join.args.get("side") or "").upper() == "LEFT":
                name = join.this.name.lower() if isinstance(
                    join.this, exp.Table) else ""
                if name:
                    out.append(name)
        return out

    def anti_join_present(self, left_table: str, left_column: str,
                          right_table: str, right_column: str) -> bool:
        """LEFT JOIN ... IS NULL, NOT EXISTS, or NOT IN anti-join forms."""
        # LEFT JOIN right + IS NULL on a right-table column, joined on the
        # expected columns (or any equality into right_table when the
        # expected pair is the FK pair).
        if right_table in self.left_join_right_tables():
            is_null = any(p.table == right_table and p.operator == "IS_NULL"
                          for p in self.predicates)
            joined = any(
                {a, c} == {left_table, right_table}
                and {b, d} == {left_column, right_column}
                for a, b, c, d in self.join_equalities)
            if is_null and joined:
                return True
        # NOT EXISTS (SELECT ... FROM right WHERE right.right_column =
        # left.left_column ...) and NOT IN (SELECT right_column FROM right).
        for node in self.tree.find_all(exp.Not):
            inner = node.this
            if isinstance(inner, exp.Exists):
                sub_tables = {t.name.lower() for t in inner.find_all(exp.Table)}
                if right_table not in sub_tables:
                    continue
                correlated = any(
                    {a, c} == {left_table, right_table}
                    and {b, d} == {left_column, right_column}
                    for a, b, c, d in self.join_equalities)
                if correlated:
                    return True
            if isinstance(inner, exp.In):
                sub_tables = {t.name.lower() for t in inner.find_all(exp.Table)}
                side = self._column_side(inner.this)
                if right_table in sub_tables and side \
                        and side == (left_table, left_column, None):
                    return True
        return False


class _Verifier:
    def __init__(self, question: str, plan: SemanticPlan | None,
                 role: Role, business_user_id: int | None,
                 catalog: Catalog, reference_date: str | None) -> None:
        self.text = " " + re.sub(r"\s+", " ", question.lower().strip()) + " "
        self.plan = plan if (plan is not None and plan.usable) else None
        self.raw_plan = plan
        self.role = role
        self.business_user_id = business_user_id
        self.catalog = catalog
        self.reference_date = reference_date
        self.issues: list[SemanticIssue] = []
        self.checks: list[str] = []
        self._seen_issues: set[tuple[str, str]] = set()

    # -- helpers -------------------------------------------------------------
    def issue(self, code: str, message: str, terminal: bool = False) -> None:
        key = (code, message)
        if key not in self._seen_issues:
            self._seen_issues.add(key)
            self.issues.append(SemanticIssue(code, message, terminal))

    def has_phrase(self, *phrases: str) -> bool:
        return any(re.search(rf"\b{re.escape(p)}\b", self.text)
                   for p in phrases)

    def predicates_on(self, shape: _SqlShape, table: str, column: str,
                      positive_only: bool = True) -> list[_Predicate]:
        return [p for p in shape.predicates
                if p.column == column
                and (p.table == table
                     or (p.table is None and table in shape.carriers(column)))
                and not (positive_only and p.negated)]

    def filter_satisfied(self, shape: _SqlShape, flt: PlanFilter) -> bool:
        preds = self.predicates_on(shape, flt.table, flt.column)
        value = _norm_value(flt.value) if not isinstance(flt.value, tuple) \
            else tuple(_norm_value(v) for v in flt.value)
        if flt.operator == "IS NULL":
            # Anti-join marker: IS NULL on any column of that table (the
            # join itself is checked separately), or the equivalent
            # NOT EXISTS / NOT IN anti-join forms, satisfy it.
            if any(p.table == flt.table and p.operator == "IS_NULL"
                   for p in shape.predicates):
                return True
            for node in shape.tree.find_all(exp.Not):
                if isinstance(node.this, (exp.Exists, exp.In)):
                    sub_tables = {t.name.lower()
                                  for t in node.this.find_all(exp.Table)}
                    if flt.table in sub_tables:
                        return True
            return False
        if flt.operator == "BETWEEN":
            lo, hi = value  # type: ignore[misc]
            for p in preds:
                if p.operator == "BETWEEN" and p.values == (lo, hi):
                    return True
            lower = any(p.operator in (">=", ">") and p.values
                        and str(p.values[0]) <= str(lo) for p in preds)
            upper = any(
                p.operator in ("<=", "<") and p.values
                and str(lo) <= str(p.values[0])
                and str(p.values[0]) <= str(_day_after(str(hi)))
                for p in preds)
            if lower and upper:
                return True
            # YEAR(col)=y [AND MONTH(col)=m] for a year/month range.
            years = {p.values[0] for p in preds
                     if p.func == "YEAR" and p.operator == "="}
            months = {p.values[0] for p in preds
                      if p.func == "MONTH" and p.operator == "="}
            lo_y, lo_m = int(str(lo)[:4]), int(str(lo)[5:7])
            hi_y, hi_m = int(str(hi)[:4]), int(str(hi)[5:7])
            if years == {lo_y} and lo_y == hi_y:
                if lo_m == 1 and hi_m == 12:
                    return True
                if months == {lo_m} and lo_m == hi_m:
                    return True
            return False
        if flt.operator == "IN":
            wanted = {_norm_value(v) for v in flt.value}  # type: ignore[union-attr]
            for p in preds:
                if p.operator == "IN" and set(p.values) == wanted:
                    return True
            eq_values = {p.values[0] for p in preds
                          if p.operator == "=" and p.values}
            return eq_values == wanted and len(wanted) > 1
        if flt.operator == "!=":
            for p in preds:
                if p.operator == "!=" and p.values == (value,):
                    return True
                if p.operator == "NOT_IN" and value in p.values:
                    return True
                if p.operator == "=" and isinstance(value, int) \
                        and value in (0, 1) and p.values == (1 - value,):
                    return True
            return False
        # Equality (the common case), incl. equivalent forms.
        for p in preds:
            if p.func:
                continue
            if p.operator == "=" and p.values == (value,):
                return True
            if p.operator == "IN" and set(p.values) == {value}:
                return True
            if p.operator == "BETWEEN" and p.values == (value, value):
                return True
            # Numeric status rule: <> 0 is = 1 (values are only 0/1).
            if p.operator == "!=" and isinstance(value, int) \
                    and value in (0, 1) and p.values == (1 - value,):
                return True
        return False

    def expect_filter(self, shape: _SqlShape, flt: PlanFilter,
                      code: str = "missing_filter") -> None:
        if self.filter_satisfied(shape, flt):
            self.checks.append(f"filter present: {flt.sql_fragment()}")
            return
        wrong = [p for p in self.predicates_on(shape, flt.table, flt.column)
                 if p.operator in ("=", "IN") and not p.func]
        if wrong and flt.operator == "=":
            got = ", ".join(str(v) for p in wrong for v in p.values)
            self.issue(
                "wrong_filter_value",
                f"semantic mismatch: {flt.table}.{flt.column} is filtered "
                f"to {got} but the question requires "
                f"{flt.sql_fragment()}"
                + (f" ({flt.concept})" if flt.concept else "")
                + "; use exactly that filter")
        else:
            self.issue(
                code,
                f"semantic mismatch: required filter "
                f"{flt.sql_fragment()} is missing"
                + (f" ({flt.concept})" if flt.concept else "")
                + "; add it")

    # -- individual check groups ---------------------------------------------
    def check_sensitive(self, shape: _SqlShape) -> None:
        index = load_catalog_index()
        for col in shape.tree.find_all(exp.Column):
            table, column = shape.resolve(col)
            tables = [table] if table else shape.carriers(column)
            if tables and all(
                    index.is_hard_denied(t, column)
                    or index.is_sensitive(t, column) for t in tables):
                self.issue(
                    "sensitive_column",
                    f"sensitive column {column} is denied for every role",
                    terminal=True)
                return
        self.checks.append("no sensitive columns referenced")

    def check_synthetic_status(self, shape: _SqlShape) -> None:
        for p in shape.predicates:
            if p.table and f"{p.table}.{p.column}" in SYNTHETIC_STATUS_COLUMNS:
                self.issue(
                    "synthetic_status_filter",
                    f"semantic mismatch: {p.table}.{p.column} holds only "
                    "synthetic placeholder values with no business meaning; "
                    "do not filter on it")
        for table, column in shape.group_columns:
            if table and f"{table}.{column}" in SYNTHETIC_STATUS_COLUMNS:
                self.issue(
                    "synthetic_status_filter",
                    f"semantic mismatch: grouping by {table}.{column} is "
                    "meaningless (synthetic placeholder values); group by "
                    "a real dimension instead")

    def check_plan_filters(self, shape: _SqlShape) -> None:
        if not self.plan:
            return
        for flt in self.plan.filters:
            self.expect_filter(shape, flt)

    def check_question_status_semantics(self, shape: _SqlShape) -> None:
        """Confirmed definitions enforced from the question itself, so
        they hold even when the planner fell back. Skipped when the
        question compares/groups by status (then no single filter is
        the meaning)."""
        planned = {(f.table, f.column, _norm_value(f.value)
                    if not isinstance(f.value, (tuple, list)) else None)
                   for f in (self.plan.filters if self.plan else [])}

        def expect(table: str, column: str, value: object,
                   concept: str) -> None:
            if (table, column, _norm_value(value)) in planned:
                return  # plan check already covers it
            self.expect_filter(shape, PlanFilter(
                table, column, "=", value, concept))

        by_status = self.has_phrase("by status", "per status",
                                    "status wise", "each status")
        compares = (self.has_phrase("active") and self.has_phrase("former"))
        unassigned_shift = self.has_phrase(
            "unassigned shift", "unassigned shifts", "no guard assigned",
            "shift with no guard", "shifts with no guard",
            "shifts have no guard", "empty shift", "empty shifts")
        if not by_status and not compares:
            if self.has_phrase("active guard", "active guards"):
                expect("users", "role_id", 3, "active guard")
                expect("users", "status", 1,
                       "active guard: still employed (users.status = 1; "
                       "employment_status never overrides it)")
            elif self.has_phrase("guard", "guards") and not unassigned_shift \
                    and "users" in shape.tables:
                expect("users", "role_id", 3, "guard")
            if self.has_phrase("active employee", "active employees",
                               "current employee", "current employees",
                               "still employed", "still working"):
                expect("users", "status", 1, "still employed")
            if self.has_phrase("former employee", "former employees",
                               "employees who left", "left the company",
                               "inactive employee", "inactive employees",
                               "inactive guard", "inactive guards"):
                expect("users", "status", 0, "has left the company")
            if self.has_phrase("active customer", "active customers",
                               "active client", "active clients",
                               "unblocked customer", "unblocked customers"):
                expect("customers", "status", 1, "numeric status rule")
            if self.has_phrase("inactive customer", "inactive customers",
                               "blocked customer", "blocked customers"):
                expect("customers", "status", 0, "numeric status rule")
            if self.has_phrase("active shift", "active shifts"):
                expect("shifts", "status", 1, "numeric status rule")
            if self.has_phrase("inactive shift", "inactive shifts",
                               "blocked shift", "blocked shifts"):
                expect("shifts", "status", 0, "numeric status rule")
            if self.has_phrase("active site", "active sites",
                               "open site", "open sites"):
                expect("sites", "status", "open", "active site")
        if self.has_phrase("probation", "probationary") \
                and not self.has_phrase("by employment status",
                                        "per employment status"):
            expect("users", "employment_status", "probation",
                   "employment stage")
        # Positive deployment (negated forms are checked as anti-joins).
        if self.has_phrase("deployed", "deployment", "deployments") \
                and not self._negated_deployment() \
                and not unassigned_shift:
            expect("shift_assignments", "status", "deployed", "deployed")
            expect("users", "status", 1,
                   "deployed counts only guards still employed")
        # employment_status = 'active' as a proxy for still-employed
        # excludes probation (who count as working) and includes people
        # who left with a stale stage: always wrong unless the question
        # explicitly asks for that stage value.
        for p in self.predicates_on(shape, "users", "employment_status"):
            if p.operator == "=" and p.values == ("active",) \
                    and not self.has_phrase("employment status") \
                    and not (self.plan and any(
                        f.table == "users"
                        and f.column == "employment_status"
                        and _norm_value(f.value) == "active"
                        for f in self.plan.filters)):
                self.issue(
                    "wrong_status_semantics",
                    "semantic mismatch: users.employment_status = 'active' "
                    "is the employment stage only — it excludes employees "
                    "on probation (who count as working) and never "
                    "overrides users.status; still-employed is "
                    "users.status = 1")

    def _negated_deployment(self) -> bool:
        return bool(re.search(
            r"\b(not|never|no|without)\s+(currently\s+)?deployed\b"
            r"|\bnot\s+assigned\b|\bunassigned\s+(guard|guards|employee|employees)\b"
            r"|\bno\s+shift\s+assigned\b|\bwithout\s+a\s+shift\b",
            self.text))

    def check_unexpected_status_filters(self, shape: _SqlShape) -> None:
        planned = {(f.table, f.column) for f in
                   (self.plan.filters if self.plan else [])}
        for p in shape.predicates:
            if p.negated or p.operator not in ("=", "IN") or not p.table:
                continue
            if (p.table, p.column) in planned:
                continue
            if f"{p.table}.{p.column}" in SYNTHETIC_STATUS_COLUMNS:
                continue  # reported by the synthetic check
            if p.column == "employment_status":
                continue  # stage semantics handled above / by plan
            if p.column not in ("status", "payment_status",
                                "publish_status"):
                continue
            # A status condition in an anti-join's ON clause (LEFT JOIN
            # assignments ON ... AND status='deployed' WHERE ... IS
            # NULL) defines the absence being tested, not a narrowing
            # filter on returned rows.
            if p.table in shape.left_join_right_tables() and any(
                    q.table == p.table and q.operator == "IS_NULL"
                    for q in shape.predicates):
                continue
            values = [str(v) for v in p.values]
            supported = False
            for value in values:
                if self.has_phrase(value):
                    supported = True
                elif value == "1" and self.has_phrase(
                        "active", "unblocked", "still employed",
                        "current", "deployed"):
                    supported = True
                elif value == "0" and self.has_phrase(
                        "inactive", "blocked", "former", "left"):
                    supported = True
                elif value == "open" and self.has_phrase("active", "open"):
                    supported = True
            if not supported:
                self.issue(
                    "unexpected_status_filter",
                    f"semantic mismatch: filter {p.table}.{p.column} = "
                    f"{', '.join(values)} is not asked for in the question "
                    "and not in the semantic plan; remove it (it silently "
                    "narrows the answer)")

    def check_aggregation(self, shape: _SqlShape) -> None:
        outer = shape.outer_aggregates
        functions = [a.function for a in outer]
        plan_agg = self.plan.aggregation if self.plan else None
        if plan_agg is not None:
            # Pre-aggregation in a CTE/subquery (the grain repair) counts:
            # the planned aggregate may live one level down when the
            # outer query only projects/joins its result.
            pool = outer if functions else shape.aggregates
            pool_functions = [a.function for a in pool]
            if plan_agg.function not in pool_functions:
                got = ", ".join(sorted(set(pool_functions))) \
                    or "no aggregate"
                self.issue(
                    "wrong_aggregation",
                    f"semantic mismatch: the question asks for "
                    f"{plan_agg.sql_fragment()} but the SQL uses {got}; "
                    f"use {plan_agg.function.upper()} as planned")
                return
            matching = [a for a in pool if a.function == plan_agg.function]
            if plan_agg.function == "count" and plan_agg.distinct:
                distinct_ok = any(
                    a.distinct and a.table == plan_agg.table
                    and a.column == plan_agg.column for a in matching)
                if not distinct_ok:
                    self.issue(
                        "missing_count_distinct",
                        f"semantic mismatch: counting people through a "
                        f"one-to-many join requires "
                        f"{plan_agg.sql_fragment()}; COUNT(*) / "
                        "COUNT(non-distinct) counts joined rows and "
                        "duplicates people with multiple rows")
            if plan_agg.function != "count" and plan_agg.column:
                metric_ok = any(
                    a.table == plan_agg.table
                    and a.column == plan_agg.column for a in matching)
                # Grain-warning plans: summing the line-level child
                # column instead of the header total is the correct
                # repair, not a mismatch.
                grain_repair = bool(self.plan and any(
                    "grain warning" in n for n in self.plan.notes)) and any(
                    a.table and self._is_child_of(a.table, plan_agg.table)  # type: ignore[arg-type]
                    for a in matching)
                if not metric_ok and not grain_repair:
                    got = ", ".join(
                        f"{a.function.upper()}({a.table}.{a.column})"
                        for a in matching)
                    self.issue(
                        "wrong_aggregation",
                        f"semantic mismatch: the question asks for "
                        f"{plan_agg.sql_fragment()} but the SQL aggregates "
                        f"{got}; aggregate the planned metric column")
            if plan_agg.function == "count" and not plan_agg.distinct \
                    and any(a.distinct for a in matching) \
                    and not (self.plan and self.plan.group_by):
                self.checks.append(
                    "note: COUNT(DISTINCT ...) used where the plan counts "
                    "rows; accepted only if it cannot change the count")
            self.checks.append(
                f"aggregation matches plan: {plan_agg.sql_fragment()}")
            return
        # No usable plan aggregation: question cues still bind.
        if self.has_phrase("how many", "count", "number of") \
                and "count" not in functions:
            self.issue(
                "wrong_aggregation",
                "semantic mismatch: the question asks how many (a count) "
                "but the SQL has no COUNT; return a count, not rows")
        elif self.has_phrase("average", "avg") and "avg" not in functions:
            self.issue(
                "wrong_aggregation",
                "semantic mismatch: the question asks for an average but "
                "the SQL has no AVG")
        elif (self.has_phrase("total", "sum")
              and self.has_phrase("amount", "salary", "salaries",
                                  "payroll", "invoice", "invoices")
              and not self.has_phrase("total number", "how many")
              and "sum" not in functions):
            self.issue(
                "wrong_aggregation",
                "semantic mismatch: the question asks for a total amount "
                "but the SQL has no SUM")
        elif self.plan and self.plan.intent == "list" and outer \
                and not shape.group_columns:
            self.issue(
                "wrong_aggregation",
                "semantic mismatch: the question asks for a list but the "
                "SQL returns only an aggregate; return the rows")

    def _is_child_of(self, table: str, parent: str) -> bool:
        return any(a == table and b == parent
                   for a, _ca, b, _cb in self.catalog.join_edges())

    def _children_of(self, parent: str) -> set[str]:
        return {a for a, _ca, b, _cb in self.catalog.join_edges()
                if b == parent and a != parent}

    def check_joins_and_fanout(self, shape: _SqlShape) -> None:
        plan = self.plan
        if plan:
            for table in plan.tables:
                if table not in shape.tables:
                    self.issue(
                        "missing_table",
                        f"semantic mismatch: planned table {table} is not "
                        "used in the SQL; the answer cannot cover the "
                        "question without it")
            for join in plan.joins:
                if join.join_type == "left_anti":
                    if shape.anti_join_present(
                            join.left_table, join.left_column,
                            join.right_table, join.right_column):
                        self.checks.append(
                            f"anti-join present: {join.left_table} with no "
                            f"{join.right_table} row")
                    else:
                        inner = any(
                            {a, c} == {join.left_table, join.right_table}
                            for a, _b, c, _d in shape.join_equalities)
                        self.issue(
                            "missing_anti_join",
                            f"semantic mismatch: the question asks for "
                            f"{join.left_table} rows with NO matching "
                            f"{join.right_table} row, which requires an "
                            f"anti-join (LEFT JOIN {join.right_table} ON "
                            f"{join.left_table}.{join.left_column} = "
                            f"{join.right_table}.{join.right_column} WHERE "
                            f"{join.right_table}.{join.right_column} IS "
                            "NULL, or NOT EXISTS)"
                            + ("; an inner join returns only rows that DO "
                               "have a match, the opposite answer"
                               if inner else ""))
                    continue
                edge_ok = any(
                    {a, c} == {join.left_table, join.right_table}
                    and {b, d} == {join.left_column, join.right_column}
                    for a, b, c, d in shape.join_equalities)
                if edge_ok:
                    self.checks.append(
                        f"join matches plan: {join.left_table}."
                        f"{join.left_column} = {join.right_table}."
                        f"{join.right_column}")
                elif join.left_table in shape.tables \
                        and join.right_table in shape.tables:
                    pair_edges = [
                        f"{a}.{b} = {c}.{d}"
                        for a, b, c, d in shape.join_equalities
                        if {a, c} == {join.left_table, join.right_table}]
                    if pair_edges:
                        self.issue(
                            "wrong_join_columns",
                            f"semantic mismatch: {join.left_table} and "
                            f"{join.right_table} are joined on "
                            f"{', '.join(pair_edges)} but the plan's FK "
                            f"path is {join.left_table}.{join.left_column} "
                            f"= {join.right_table}.{join.right_column}; "
                            "join on the planned columns")
                    else:
                        self.issue(
                            "missing_join_condition",
                            f"semantic mismatch: no join condition connects "
                            f"{join.left_table} to {join.right_table} on "
                            f"{join.left_table}.{join.left_column} = "
                            f"{join.right_table}.{join.right_column} "
                            "(cartesian or wrong-path join)")
            # Extra tables: an unplanned inner join silently filters rows;
            # a child table additionally duplicates aggregates (fan-out).
            for table in shape.tables:
                if table in plan.tables:
                    continue
                mentioned = any(
                    part in self.text for part in table.split("_")
                    if len(part) > 3)
                if not mentioned:
                    self.issue(
                        "unexpected_table_join",
                        f"semantic mismatch: table {table} is joined but "
                        "is neither in the semantic plan nor mentioned in "
                        "the question; joining it filters/duplicates rows "
                        "the question did not ask about — remove it")
                else:
                    self.checks.append(
                        f"note: supplementary table {table} mentioned in "
                        "the question")
        self._check_fanout(shape)

    def _check_fanout(self, shape: _SqlShape) -> None:
        outer = shape.outer_aggregates
        anti_right = set()
        if self.plan:
            anti_right = {j.right_table for j in self.plan.joins
                          if j.join_type == "left_anti"}
        for agg in outer:
            if agg.function in ("sum", "avg") and agg.table:
                children = [t for t in shape.tables
                            if t != agg.table
                            and self._is_child_of(t, agg.table)
                            and t not in anti_right]
                if children:
                    self.issue(
                        "fan_out_duplication",
                        f"semantic mismatch: {agg.function.upper()}"
                        f"({agg.table}.{agg.column}) is a header-level "
                        f"value but the SQL joins child table(s) "
                        f"{', '.join(children)}, duplicating it once per "
                        "child row; aggregate before joining the child, "
                        "or sum a line-level column")
            if agg.function == "count" and not agg.distinct:
                counted = agg.table or (
                    self.plan.primary_table if self.plan else
                    (shape.tables[0] if shape.tables else None))
                if not counted:
                    continue
                # Counting the child rows themselves is fine; counting a
                # parent through its child duplicates the parent.
                if agg.table and agg.column \
                        and self._is_child_of(agg.table, counted):
                    continue
                children = [t for t in shape.tables
                            if t != counted
                            and self._is_child_of(t, counted)
                            and t not in anti_right
                            and not shape.anti_join_present(
                                counted, self._pk(counted), t,
                                self._fk_column(t, counted) or "")]
                if children:
                    self.issue(
                        "fan_out_duplication",
                        f"semantic mismatch: COUNT over {counted} joins "
                        f"child table(s) {', '.join(children)}, so "
                        f"{counted} rows with multiple child rows are "
                        f"counted repeatedly; use COUNT(DISTINCT "
                        f"{counted}.{self._pk(counted)}) if the question "
                        f"counts {counted}, or count the child rows "
                        "explicitly")
        # List of parent rows through a child join duplicates names.
        if self.plan and self.plan.intent == "list" \
                and not shape.select_distinct and not shape.group_columns:
            primary = self.plan.primary_table
            if primary:
                children = [t for t in shape.tables
                            if t != primary
                            and self._is_child_of(t, primary)
                            and t not in anti_right]
                proj_tables = set()
                for proj in shape.projections:
                    if isinstance(proj, exp.Column):
                        table, _col = shape.resolve(proj)
                        if table:
                            proj_tables.add(table)
                if children and proj_tables <= {primary}:
                    self.issue(
                        "fan_out_duplication",
                        f"semantic mismatch: listing {primary} rows "
                        f"through child table(s) {', '.join(children)} "
                        "duplicates each parent row per child row; use "
                        "SELECT DISTINCT or count/group instead")

    def _pk(self, table: str) -> str:
        info = self.catalog.table(table)
        return info.primary_key[0] if info and info.primary_key else "id"

    def _fk_column(self, child: str, parent: str) -> str | None:
        for a, col_a, b, _col_b in self.catalog.join_edges():
            if a == child and b == parent:
                return col_a
        return None

    def check_group_by(self, shape: _SqlShape) -> None:
        plan = self.plan
        include_zero = bool(re.search(
            r"including zero|even if (none|no|zero)|zero count|"
            r"include (all|zero)|all \w+ including", self.text))
        if plan and plan.group_by:
            for item in plan.group_by:
                table, _, column = item.partition(".")
                if (table, column) in shape.group_columns:
                    self.checks.append(f"group by matches plan: {item}")
                elif any(t == table for t, _c in shape.group_columns):
                    got = ", ".join(f"{t}.{c}" for t, c in shape.group_columns)
                    self.issue(
                        "wrong_group_by",
                        f"semantic mismatch: grouped by {got} but the "
                        f"question asks for a breakdown by {item}; select "
                        f"{item} with the aggregate and GROUP BY {item} "
                        "(name + count shape, not id groups)")
                else:
                    self.issue(
                        "missing_group_by",
                        f"semantic mismatch: the question asks for a "
                        f"breakdown by {item} but the SQL has no GROUP BY "
                        f"{item}; select {item} and the aggregate, grouped "
                        f"by {item}")
                # Projection shape: dimension label + aggregate, no ids.
                proj_columns = [shape.resolve(p) for p in shape.projections
                                if isinstance(p, exp.Column)]
                if shape.group_columns and (table, column) not in proj_columns:
                    self.issue(
                        "wrong_group_by_shape",
                        f"semantic mismatch: {item} is grouped but not "
                        "selected; a breakdown must return the dimension "
                        "label with its aggregate")
                if not self.has_phrase("id", "ids"):
                    for t, c in proj_columns:
                        if c.endswith("_id"):
                            self.issue(
                                "wrong_group_by_shape",
                                f"semantic mismatch: breakdown selects "
                                f"{t}.{c}, an id the question did not ask "
                                "for; return only the dimension name and "
                                "the aggregate")
            # Zero-count groups.
            dim_tables = {item.partition(".")[0] for item in plan.group_by}
            left_right = shape.left_join_right_tables()
            preserved_dim = bool(dim_tables - set(left_right)) and bool(
                set(left_right) & set(shape.tables) - dim_tables)
            count_star = any(a.function == "count" and a.column is None
                             for a in shape.outer_aggregates)
            if include_zero:
                if not preserved_dim or count_star:
                    self.issue(
                        "wrong_group_by_shape",
                        "semantic mismatch: the question asks to include "
                        "zero-count groups, which requires LEFT JOIN from "
                        "the dimension table and COUNT(child key), not "
                        "COUNT(*)/INNER JOIN (which drops or miscounts "
                        "empty groups)")
            elif preserved_dim and left_right:
                # Dimension preserved through a LEFT JOIN to the fact
                # side invents zero-count groups nobody asked for —
                # unless that left join is the planned anti-join.
                anti_right = {j.right_table for j in plan.joins
                              if j.join_type == "left_anti"}
                if not set(left_right) <= anti_right:
                    self.issue(
                        "zero_count_groups",
                        "semantic mismatch: LEFT JOIN from the dimension "
                        "table includes zero-count groups the question did "
                        "not ask for; use INNER JOIN (or HAVING "
                        "COUNT(...) > 0) so only groups with rows appear")
            return
        if shape.group_columns:
            group_cue = self.has_phrase("by", "per", "each", "wise",
                                        "breakdown", "top")
            if plan and plan.aggregation and not group_cue:
                got = ", ".join(f"{t}.{c}" for t, c in shape.group_columns)
                self.issue(
                    "unexpected_group_by",
                    f"semantic mismatch: the question asks for a single "
                    f"aggregate but the SQL groups by {got}, returning one "
                    "row per group instead of the total; remove GROUP BY")

    def check_limit(self, shape: _SqlShape) -> None:
        expected = self.plan.limit if self.plan else None
        if expected is None:
            top = re.search(r"\btop\s+(\d{1,3})\b", self.text)
            expected = int(top.group(1)) if top else None
        if expected is None:
            return
        if shape.limit != expected:
            self.issue(
                "wrong_limit",
                f"semantic mismatch: the question asks for the top "
                f"{expected} but the SQL "
                + (f"has LIMIT {shape.limit}" if shape.limit is not None
                   else "has no LIMIT")
                + f"; use LIMIT {expected}")
        if shape.outer_aggregates and not shape.has_order_by:
            self.issue(
                "missing_order_by",
                "semantic mismatch: a top-N aggregate without ORDER BY "
                "returns arbitrary rows; order by the aggregate "
                "descending")

    def check_negation(self, shape: _SqlShape) -> None:
        # Not-deployed / unassigned person: anti-join, never a positive
        # deployed filter. (Plan anti-joins are checked in joins; this
        # covers the planner-fallback negation path.)
        if self._negated_deployment():
            anti = shape.anti_join_present(
                "users", "user_id", "shift_assignments", "user_id")
            positive = [p for p in self.predicates_on(
                shape, "shift_assignments", "status")
                if p.operator == "=" and p.values == ("deployed",)]
            # A deployed predicate inside NOT EXISTS is recorded negated
            # and excluded above; a positive one inverts the question.
            if positive:
                self.issue(
                    "negation_ignored",
                    "semantic mismatch: the question asks who is NOT "
                    "deployed but the SQL filters "
                    "shift_assignments.status = 'deployed' positively, "
                    "returning the opposite set; use an anti-join "
                    "(LEFT JOIN shift_assignments ... IS NULL or "
                    "NOT EXISTS a deployed assignment)")
            elif not anti:
                self.issue(
                    "missing_anti_join",
                    "semantic mismatch: the question asks who is NOT "
                    "deployed / unassigned, which requires an anti-join "
                    "from users to shift_assignments (LEFT JOIN ... "
                    "WHERE shift_assignments.shift_assignment_id IS NULL, "
                    "or NOT EXISTS); counting assignment rows answers "
                    "the opposite question")
            else:
                self.checks.append("negation handled as anti-join")
        # "not <status value>" / "excluding <value>": positive equality
        # to the negated value inverts the question; no predicate at
        # all silently includes it.
        vocab_values = {str(v) for spec in STATUS_VOCABULARIES.values()
                        for v in spec["values"] if isinstance(v, str)}
        for value in sorted(vocab_values):
            if len(value) < 4 or value == "deployed":
                continue
            if not re.search(
                    rf"\b(not|never|excluding|except|without)\s+"
                    rf"(currently\s+)?{re.escape(value)}\b", self.text):
                continue
            carriers = [key.split(".")[0] for key, spec
                        in STATUS_VOCABULARIES.items()
                        if value in spec["values"]]
            positive = any(
                p.operator == "=" and p.values == (value,)
                for t in carriers
                for p in self.predicates_on(shape, t, "status"))
            excluded = any(
                (p.operator == "!=" and p.values == (value,))
                or (p.operator == "NOT_IN" and value in p.values)
                for t in carriers
                for p in self.predicates_on(shape, t, "status"))
            if positive:
                self.issue(
                    "negation_ignored",
                    f"semantic mismatch: the question excludes "
                    f"'{value}' but the SQL filters status = '{value}' "
                    f"positively; use status <> '{value}'")
            elif not excluded and any(t in shape.tables for t in carriers):
                self.issue(
                    "negation_ignored",
                    f"semantic mismatch: the question excludes "
                    f"'{value}' but the SQL has no status <> '{value}' "
                    "filter, so those rows are silently included")

    def check_date_number_grounding(self, shape: _SqlShape) -> None:
        allowed_dates = self._allowed_dates()
        question_numbers = {float(n) for n in re.findall(
            r"\b\d+(?:\.\d+)?\b", self.text)}
        planned_columns = {(f.table, f.column) for f in
                           (self.plan.filters if self.plan else [])}
        for p in shape.predicates:
            if p.negated:
                continue
            for value in p.values:
                if isinstance(value, str) and re.fullmatch(
                        r"\d{4}-\d{2}-\d{2}", value):
                    if value not in allowed_dates:
                        self.issue(
                            "date_filter_mismatch",
                            f"semantic mismatch: SQL filters on date "
                            f"{value}, which does not come from the "
                            "question; use the date/period the question "
                            "actually names")
                elif p.func in ("YEAR", "MONTH") and isinstance(value, int):
                    allowed = self._allowed_date_parts(p.func)
                    if allowed and value not in allowed:
                        self.issue(
                            "date_filter_mismatch",
                            f"semantic mismatch: SQL filters "
                            f"{p.func}({p.column}) = {value}, which does "
                            "not match the period named in the question")
                elif isinstance(value, (int, float)) and not p.func:
                    if (p.table, p.column) in planned_columns:
                        continue
                    if p.column in ("status", "role_id") \
                            or p.column.endswith("_id"):
                        continue
                    if value in (0, 1):
                        continue
                    if float(value) not in question_numbers:
                        self.issue(
                            "unexpected_number_filter",
                            f"semantic mismatch: SQL filters "
                            f"{p.table}.{p.column} {p.operator} {value}, "
                            "a number that does not appear in the "
                            "question; do not invent thresholds — use "
                            "only numbers the question gives")

    def _allowed_dates(self) -> set[str]:
        allowed: set[str] = set()
        for iso in re.findall(r"\b\d{4}-\d{2}-\d{2}\b", self.text):
            allowed.add(iso)
        years = [int(y) for y in re.findall(r"\b(20\d{2})\b", self.text)]
        months = [m for name, m in _MONTHS.items()
                  if re.search(rf"\b{name}\b", self.text)]
        for year in years:
            allowed.add(f"{year}-01-01")
            allowed.add(f"{year}-12-31")
            allowed.add(f"{year + 1}-01-01")
            for month in months:
                last = calendar.monthrange(year, month)[1]
                allowed.add(f"{year}-{month:02d}-01")
                allowed.add(f"{year}-{month:02d}-{last:02d}")
                nxt = date(year, month, last) + timedelta(days=1)
                allowed.add(nxt.isoformat())
        # Relative periods resolve against the reference date.
        ref = None
        if self.reference_date:
            try:
                ref = date.fromisoformat(self.reference_date)
            except ValueError:
                ref = None
        if ref:
            if self.has_phrase("today", "currently", "now", "current"):
                allowed.add(ref.isoformat())
            for phrase, delta_months in (("this month", 0),
                                         ("last month", -1),
                                         ("next month", 1)):
                if phrase in self.text:
                    month = ref.month + delta_months
                    year = ref.year + (month - 1) // 12
                    month = (month - 1) % 12 + 1
                    last = calendar.monthrange(year, month)[1]
                    allowed.add(f"{year}-{month:02d}-01")
                    allowed.add(f"{year}-{month:02d}-{last:02d}")
                    allowed.add((date(year, month, last)
                                 + timedelta(days=1)).isoformat())
            for phrase, delta_years in (("this year", 0), ("last year", -1),
                                        ("next year", 1)):
                if phrase in self.text:
                    year = ref.year + delta_years
                    allowed.add(f"{year}-01-01")
                    allowed.add(f"{year}-12-31")
                    allowed.add(f"{year + 1}-01-01")
        return allowed

    def _allowed_date_parts(self, func: str) -> set[int]:
        allowed: set[int] = set()
        if func == "YEAR":
            allowed |= {int(y) for y in re.findall(r"\b(20\d{2})\b", self.text)}
        else:
            allowed |= {m for name, m in _MONTHS.items()
                        if re.search(rf"\b{name}\b", self.text)}
        if self.reference_date and re.search(
                r"\b(last|this|next) (month|year)\b", self.text):
            try:
                ref = date.fromisoformat(self.reference_date)
            except ValueError:
                return allowed
            if func == "YEAR":
                allowed |= {ref.year - 1, ref.year, ref.year + 1}
            else:
                allowed |= {((ref.month + d - 1) % 12) + 1
                            for d in (-1, 0, 1)}
        return allowed

    def check_guard_scope(self, shape: _SqlShape) -> None:
        if self.role != Role.guard:
            return
        own = [t for t in shape.tables if t in OWN_ROW_TABLES]
        if not own:
            return
        if self.business_user_id is None:
            self.issue(
                "guard_scope_unlinked",
                "guard account is not linked to a business user; "
                "personal records cannot be scoped safely",
                terminal=True)
            return
        for table in own:
            scoped = any(
                p.operator == "=" and p.values == (self.business_user_id,)
                for p in self.predicates_on(shape, table, "user_id"))
            if not scoped:
                self.issue(
                    "guard_row_scope",
                    f"semantic mismatch: {table} holds personal records "
                    f"and must be restricted to the caller's own rows "
                    f"({table}.user_id = {self.business_user_id}); "
                    "unscoped personal-record queries are never executed")
            else:
                self.checks.append(f"guard row scope present: {table}")


def _day_after(iso: str) -> str:
    try:
        return (date.fromisoformat(iso) + timedelta(days=1)).isoformat()
    except ValueError:
        return iso


def verify_sql_semantics(
    sql: str,
    question: str,
    plan: SemanticPlan | None,
    role: Role,
    *,
    business_user_id: int | None = None,
    catalog: Catalog | None = None,
    reference_date: str | None = None,
) -> SemanticVerification:
    """Verify generated SQL against the normalized question + P1 plan.

    ``question`` must be the normalized English form (P2) so cues match
    across languages. Never raises for ordinary input: an unparseable
    statement is a mismatch (the safety validator rejects it first in
    the engine; here it simply cannot be verified)."""
    catalog = catalog or load_catalog()
    verifier = _Verifier(question, plan, role, business_user_id,
                         catalog, reference_date)
    try:
        shape = _SqlShape(sql, catalog)
    except Exception:  # noqa: BLE001 - unverifiable SQL must not execute
        verifier.issue(
            "unparseable_sql",
            "semantic mismatch: SQL could not be parsed for semantic "
            "verification; produce one plain SELECT statement")
        return SemanticVerification(False, verifier.issues, verifier.checks)
    verifier.check_sensitive(shape)
    verifier.check_synthetic_status(shape)
    verifier.check_plan_filters(shape)
    verifier.check_question_status_semantics(shape)
    verifier.check_unexpected_status_filters(shape)
    verifier.check_aggregation(shape)
    verifier.check_joins_and_fanout(shape)
    verifier.check_group_by(shape)
    verifier.check_limit(shape)
    verifier.check_negation(shape)
    verifier.check_date_number_grounding(shape)
    verifier.check_guard_scope(shape)
    return SemanticVerification(
        ok=not verifier.issues,
        issues=verifier.issues,
        checks=verifier.checks,
    )
