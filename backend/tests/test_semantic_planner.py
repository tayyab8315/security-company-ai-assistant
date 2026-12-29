"""P1 global semantic schema planner tests — NO live LLM calls.

The planner is deterministic: concept resolution, join paths, status
semantics, aggregation intent, permission filtering, sensitive-column
exclusion and fallback are all asserted directly on the structured
plan. Engine integration uses a fake gateway + fake execution and
asserts the SQL-generation prompt consumes the plan, and that a
low-confidence plan falls back to the previous linking-only prompt.
"""
from __future__ import annotations

import json

import pytest

from app.database.models import Role
from app.execution.service import ExecutionResult
from app.text_to_sql import engine as engine_module
from app.text_to_sql.engine import TextToSQLEngine
from app.text_to_sql.planner import plan_query


def _filters(plan) -> set[str]:
    return {f.sql_fragment() for f in plan.filters}


# ---------------------------------------------------------------------------
# Concept resolution + status semantics
# ---------------------------------------------------------------------------
def test_active_guard_concept():
    plan = plan_query("How many active guards are there?", Role.admin)
    assert plan.usable and plan.concepts == ["active_guard"]
    assert plan.tables == ["users"]
    assert _filters(plan) == {"users.role_id = 3", "users.status = 1"}
    assert plan.aggregation.sql_fragment() == "COUNT(*)"
    assert plan.llm_calls == 0


def test_deployed_guard_composes_and_counts_distinct_people():
    plan = plan_query("How many guards are currently deployed?", Role.admin)
    assert plan.usable
    assert set(plan.concepts) == {"deployed", "guard"}
    assert plan.tables == ["shift_assignments", "users"]
    assert _filters(plan) == {
        "shift_assignments.status = 'deployed'",
        "users.status = 1",  # left employees' assignments never count
        "users.role_id = 3",
    }
    assert plan.aggregation.sql_fragment() == "COUNT(DISTINCT users.user_id)"


def test_probation_is_stage_only_and_never_overrides_status():
    plan = plan_query("How many employees are on probation?", Role.admin)
    assert plan.usable
    assert _filters(plan) == {"users.employment_status = 'probation'"}
    # No users.status filter is invented for a stage question, and the
    # guardrail note travels with the plan.
    assert any("never override" in n for n in plan.notes)


def test_active_employees_on_probation_compose_both_rules():
    plan = plan_query(
        "How many active employees are on probation?", Role.admin)
    assert _filters(plan) == {
        "users.status = 1",
        "users.employment_status = 'probation'",
    }


def test_former_employee_is_status_zero():
    plan = plan_query("How many former employees are there?", Role.admin)
    assert _filters(plan) == {"users.status = 0"}


def test_roman_urdu_still_employed():
    plan = plan_query(
        "Company mein abhi kul kitne mulazimeen kaam kar rahe hain?",
        Role.admin)
    assert plan.usable and "active_employee" in plan.concepts
    assert "users.status = 1" in _filters(plan)


def test_numeric_status_rule_generalises_to_customers_and_shifts():
    plan = plan_query("How many inactive customers are there?", Role.admin)
    assert "customers.status = 0" in _filters(plan)
    plan = plan_query("List blocked customers", Role.admin)
    assert "customers.status = 0" in _filters(plan)
    plan = plan_query("How many active shifts are there?", Role.admin)
    assert "shifts.status = 1" in _filters(plan)


def test_active_site_uses_string_vocabulary_not_numeric_rule():
    plan = plan_query("List active sites", Role.admin)
    assert _filters(plan) == {"sites.status = 'open'"}


def test_status_vocabulary_value_filter():
    plan = plan_query("How many leave requests are pending?", Role.admin)
    assert plan.tables == ["leave_requests"]
    assert _filters(plan) == {"leave_requests.status = 'pending'"}


def test_synthetic_status_is_never_planned_as_filter():
    # invoice_runs.status holds synthetic placeholders only.
    plan = plan_query("Invoice total by status", Role.admin)
    assert not any(f.table == "invoice_runs" and f.column == "status"
                   for f in plan.filters)
    assert plan.group_by == []


# ---------------------------------------------------------------------------
# Join paths
# ---------------------------------------------------------------------------
def test_unassigned_shift_is_anti_join_without_guard_filter():
    plan = plan_query("Which shifts have no guard assigned yet?", Role.admin)
    assert plan.usable and plan.concepts == ["unassigned_shift"]
    assert plan.tables == ["shifts", "shift_assignments"]
    assert len(plan.joins) == 1 and plan.joins[0].join_type == "left_anti"
    assert "shift_assignments.shift_assignment_id IS NULL" in _filters(plan)
    # "no guard" is an absence, not a guard filter on users.
    assert "users" not in plan.tables


def test_unassigned_guards_anti_join_keeps_guard_filter():
    plan = plan_query("List unassigned guards", Role.admin)
    assert plan.joins[0].join_type == "left_anti"
    assert "users.role_id = 3" in _filters(plan)


def test_deployed_at_site_joins_through_shifts_not_attendance():
    plan = plan_query(
        "List guards deployed at the Harbor Mall site", Role.admin)
    assert plan.tables == [
        "shift_assignments", "users", "shifts", "sites"]
    joined = {(j.left_table, j.right_table) for j in plan.joins}
    assert ("shift_assignments", "shifts") in joined
    assert ("shifts", "sites") in joined
    # Grain-changing bridges must not be chosen.
    assert "attendance_records" not in plan.tables
    assert "user_sites" not in plan.tables
    assert "site_incidents" not in plan.tables


def test_customer_of_site_join():
    plan = plan_query(
        "Which customer does the site Harbor Mall Main Entrance "
        "belong to?", Role.admin)
    assert plan.tables == ["sites", "customers"]
    assert plan.joins[0].sql_fragment() == (
        "JOIN customers ON sites.customer_id = customers.customer_id")


def test_employee_count_by_role_groups_by_role_name():
    plan = plan_query("Show employee count by role", Role.admin)
    assert plan.primary_table == "users"
    assert plan.tables == ["users", "roles"]
    assert plan.group_by == ["roles.name"]
    assert plan.aggregation.sql_fragment() == "COUNT(*)"


def test_leave_balance_detail_joins_user_and_type():
    plan = plan_query(
        "Guard One ki annual leave balance kitni hai?", Role.admin)
    assert plan.intent == "detail"  # a metric lookup, not a count
    assert plan.primary_table == "leave_balances"
    assert set(plan.tables) == {"leave_balances", "users", "leave_types"}
    assert "leave_types.code = 'annual'" in _filters(plan)
    assert any("balance_days" in n for n in plan.notes)


# ---------------------------------------------------------------------------
# Aggregation / group-by intent
# ---------------------------------------------------------------------------
def test_invoice_total_metric_and_group_by_customer():
    plan = plan_query("Total invoice amount by customer", Role.admin)
    assert plan.aggregation.sql_fragment() == "SUM(invoice_runs.total_amount)"
    assert plan.group_by == ["customers.name"]
    # invoice_lines must not be dragged in (would duplicate the SUM).
    assert "invoice_lines" not in plan.tables


def test_total_amount_of_invoices_resolves_metric_column():
    plan = plan_query("What is the total amount of all invoices?", Role.admin)
    assert plan.usable
    assert plan.aggregation.sql_fragment() == "SUM(invoice_runs.total_amount)"


def test_header_total_grain_warning_when_grouping_through_lines():
    plan = plan_query("Total payroll by department", Role.admin)
    assert any("grain warning" in n for n in plan.notes)


def test_explicit_month_year_date_filter():
    plan = plan_query(
        "How many attendance records were recorded in October 2026?",
        Role.admin)
    assert ("attendance_records.work_date BETWEEN '2026-10-01' "
            "AND '2026-10-31'") in _filters(plan)


def test_top_n_limit():
    plan = plan_query("Top 5 sites by attendance count", Role.admin)
    assert plan.limit == 5


# ---------------------------------------------------------------------------
# Permission filtering, row scope, sensitive exclusion
# ---------------------------------------------------------------------------
def test_required_table_outside_role_access_falls_back_without_leaking():
    # Guards may not access users; clients may not access payroll.
    plan = plan_query("How many active guards are there?", Role.guard)
    assert not plan.usable and plan.tables == []
    assert "outside this role's access" in plan.fallback_reason
    plan = plan_query("What is the total payroll?", Role.client)
    assert not plan.usable and plan.tables == []


def test_guard_row_scope_filter_in_plan():
    plan = plan_query("How many attendance records do I have?",
                      Role.guard, business_user_id=3)
    assert plan.usable
    assert "attendance_records.user_id = 3" in _filters(plan)


def test_sensitive_columns_never_enter_plan():
    for question in ("List guards and their passport numbers",
                     "List bank accounts"):
        plan = plan_query(question, Role.admin)
        rendered = plan.render_for_prompt() + json.dumps(plan.to_dict())
        for banned in ("passport_number", "password", "account_number",
                       "token"):
            assert banned not in rendered, (question, banned)


def test_plan_tables_are_always_role_accessible():
    questions = [
        "How many active guards are deployed at each site?",
        "Total invoice amount by customer",
        "How many leave requests are pending?",
        "List all sites and their status",
    ]
    for role in Role:
        for question in questions:
            plan = plan_query(question, role, business_user_id=3)
            from app.schema_catalog.service import load_catalog
            catalog = load_catalog()
            assert all(catalog.role_can_access_table(role, t)
                       for t in plan.tables), (role, question, plan.tables)


# ---------------------------------------------------------------------------
# Fallback behaviour
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("question", [
    "Show me the data",
    "Tell me something interesting",
    "How many guards are not deployed?",  # unresolved negation
])
def test_low_confidence_or_negation_falls_back(question):
    plan = plan_query(question, Role.admin)
    assert not plan.usable
    assert plan.fallback_reason


def test_planner_failure_returns_unusable_plan_not_exception():
    plan = plan_query("How many active guards?", Role.admin,
                      catalog=object())  # type: ignore[arg-type]
    assert not plan.usable
    assert "planner failed" in plan.fallback_reason


# ---------------------------------------------------------------------------
# Engine integration (fake gateway + fake execution, zero live calls)
# ---------------------------------------------------------------------------
class _FakeGateway:
    def __init__(self, sql: str | list[str]):
        self.sqls = [sql] if isinstance(sql, str) else list(sql)
        self.calls: list[list[dict]] = []

    def chat(self, *, task, messages, structured=False):
        self.calls.append(messages)
        sql = self.sqls[min(len(self.calls) - 1, len(self.sqls) - 1)]
        content = json.dumps({
            "plan": {"intent": "count", "tables": ["users"]},
            "sql": sql,
        })
        return {"choices": [{"message": {"content": content}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5}}


def _engine(monkeypatch, sql) -> tuple[TextToSQLEngine, _FakeGateway]:
    gateway = _FakeGateway(sql)
    monkeypatch.setattr(
        engine_module, "execute_sql",
        lambda sql, **kw: ExecutionResult(
            rows=[{"n": 1}] if "COUNT" in sql.upper() else [],
            columns=["n"], row_count=1))
    return TextToSQLEngine(gateway=gateway), gateway  # type: ignore[arg-type]


def test_engine_prompt_consumes_semantic_plan(monkeypatch):
    engine, gateway = _engine(
        monkeypatch,
        "SELECT COUNT(*) AS n FROM users "
        "WHERE role_id = 3 AND status = 1")
    outcome = engine.ask("How many active guards are there?",
                         role=Role.admin)
    assert outcome.status == "ok", outcome.error
    assert len(gateway.calls) == 1  # planner added zero LLM calls
    prompt = gateway.calls[0][-1]["content"]
    assert "SEMANTIC PLAN" in prompt
    assert "users.status = 1" in prompt
    assert "users.role_id = 3" in prompt
    assert outcome.semantic_plan["usable"] is True
    assert outcome.plan["semantic_plan"]["concepts"] == ["active_guard"]
    assert outcome.usage["planner_llm_calls"] == 0
    assert outcome.usage["planner_usable"] is True


def test_engine_falls_back_to_linking_only_prompt(monkeypatch):
    # Planner falls back on the unresolved negation (no SEMANTIC PLAN in
    # the prompt, previous linking-only path). Since P3, the first
    # generated SQL — counting assignment rows for "not deployed", the
    # opposite question — is caught by semantic verification before
    # execution and repaired through the bounded correction loop.
    engine, gateway = _engine(monkeypatch, [
        "SELECT COUNT(DISTINCT user_id) AS n FROM shift_assignments",
        "SELECT COUNT(*) AS n FROM users "
        "LEFT JOIN shift_assignments "
        "ON shift_assignments.user_id = users.user_id "
        "WHERE users.role_id = 3 "
        "AND shift_assignments.shift_assignment_id IS NULL",
    ])
    outcome = engine.ask("How many guards are not deployed?",
                         role=Role.admin)
    assert outcome.status == "ok", outcome.error
    prompt = gateway.calls[0][-1]["content"]
    assert "SEMANTIC PLAN" not in prompt  # previous path, unchanged
    assert outcome.usage["planner_usable"] is False
    assert outcome.semantic_plan["fallback_reason"]
    assert outcome.attempts == 2
    assert "anti-join" in gateway.calls[1][-1]["content"]
    assert outcome.usage["semantic_verification_ok"] is True


def test_sensitive_demand_denied_before_planner_and_llm(monkeypatch):
    engine, gateway = _engine(monkeypatch, "SELECT COUNT(*) AS n FROM users")
    outcome = engine.ask("Show me passport numbers of all guards",
                         role=Role.admin)
    assert outcome.status == "denied"
    assert gateway.calls == []
    assert outcome.semantic_plan is None
