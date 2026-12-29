"""P3 SQL semantic verification tests — NO live LLM calls, no DB.

Deterministic AST checks that generated SQL means what the normalized
question + P1 semantic plan asked, before execution: correct SQL (incl.
equivalent forms) passes; wrong status semantics, missing/wrong
filters, wrong aggregation, missing COUNT DISTINCT, fan-out joins,
wrong group-by shape / zero-count groups, missing anti-join, negation
inversion, date/number mismatch, synthetic-status filters and guard
row-scope violations are caught with specific feedback. Engine
integration uses a fake gateway + fake execution and asserts the
bounded correction loop repairs a mismatch, never executes a wrong
query, and fails honestly when correction is exhausted.
"""
from __future__ import annotations

import json

import pytest

from app.database.models import Role
from app.execution.service import ExecutionResult
from app.text_to_sql import engine as engine_module
from app.text_to_sql.engine import TextToSQLEngine
from app.text_to_sql.planner import plan_query
from app.text_to_sql.semantic_verifier import verify_sql_semantics


def _verify(question, sql, role=Role.admin, business_user_id=None):
    plan = plan_query(question, role, business_user_id=business_user_id)
    return verify_sql_semantics(
        sql, question, plan, role,
        business_user_id=business_user_id,
        reference_date="2026-11-30")


def _codes(result) -> set[str]:
    return {i.code for i in result.issues}


# ---------------------------------------------------------------------------
# Correct SQL passes (including equivalent forms)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("question,sql", [
    ("How many active guards are there?",
     "SELECT COUNT(*) AS n FROM users WHERE role_id = 3 AND status = 1"),
    # Equivalent forms: IN (x), <> 0 for the numeric status rule.
    ("How many active guards are there?",
     "SELECT COUNT(*) AS n FROM users WHERE role_id IN (3) AND status <> 0"),
    ("How many guards are currently deployed?",
     "SELECT COUNT(DISTINCT users.user_id) AS n FROM shift_assignments "
     "JOIN users ON shift_assignments.user_id = users.user_id "
     "WHERE shift_assignments.status = 'deployed' AND users.status = 1 "
     "AND users.role_id = 3"),
    ("Which shifts have no guard assigned yet?",
     "SELECT shifts.name FROM shifts LEFT JOIN shift_assignments "
     "ON shift_assignments.shift_id = shifts.shift_id "
     "WHERE shift_assignments.shift_assignment_id IS NULL"),
    # NOT EXISTS anti-join form.
    ("List unassigned guards",
     "SELECT users.name FROM users WHERE users.role_id = 3 AND NOT EXISTS "
     "(SELECT 1 FROM shift_assignments "
     "WHERE shift_assignments.user_id = users.user_id)"),
    ("Show employee count by role",
     "SELECT roles.name, COUNT(*) AS n FROM users "
     "JOIN roles ON users.role_id = roles.role_id GROUP BY roles.name"),
    # Zero-count groups explicitly requested: LEFT JOIN + COUNT(key).
    ("Employee count by role including zero count roles",
     "SELECT roles.name, COUNT(users.user_id) AS n FROM roles "
     "LEFT JOIN users ON users.role_id = roles.role_id "
     "GROUP BY roles.name"),
    ("Total invoice amount by customer",
     "SELECT customers.name, SUM(invoice_runs.total_amount) AS total "
     "FROM invoice_runs JOIN customers "
     "ON invoice_runs.customer_id = customers.customer_id "
     "GROUP BY customers.name"),
    ("What is the total amount of all invoices?",
     "SELECT SUM(total_amount) AS total FROM invoice_runs"),
    # Date range equivalents: BETWEEN, >=/< next month, YEAR()+MONTH().
    ("How many attendance records were recorded in October 2026?",
     "SELECT COUNT(*) AS n FROM attendance_records "
     "WHERE work_date BETWEEN '2026-10-01' AND '2026-10-31'"),
    ("How many attendance records were recorded in October 2026?",
     "SELECT COUNT(*) AS n FROM attendance_records "
     "WHERE work_date >= '2026-10-01' AND work_date < '2026-11-01'"),
    ("How many attendance records were recorded in October 2026?",
     "SELECT COUNT(*) AS n FROM attendance_records "
     "WHERE YEAR(work_date) = 2026 AND MONTH(work_date) = 10"),
    ("How many former employees are there?",
     "SELECT COUNT(*) AS n FROM users WHERE status = 0"),
    ("How many active employees are on probation?",
     "SELECT COUNT(*) AS n FROM users WHERE status = 1 "
     "AND employment_status = 'probation'"),
    ("List active sites",
     "SELECT sites.name, sites.status FROM sites "
     "WHERE sites.status = 'open'"),
    ("How many leave requests are pending?",
     "SELECT COUNT(*) AS n FROM leave_requests WHERE status = 'pending'"),
    ("How many leave requests are not pending?",
     "SELECT COUNT(*) AS n FROM leave_requests WHERE status <> 'pending'"),
    ("Top 5 sites by attendance count",
     "SELECT sites.name, COUNT(*) AS n FROM attendance_records "
     "JOIN sites ON attendance_records.site_id = sites.site_id "
     "GROUP BY sites.name ORDER BY n DESC LIMIT 5"),
    ("List all employees", "SELECT users.name FROM users"),
    # Anti-join with the absence defined in the ON clause.
    ("Which shifts have no guard assigned yet?",
     "SELECT shifts.name FROM shifts LEFT JOIN shift_assignments "
     "ON shift_assignments.shift_id = shifts.shift_id "
     "AND shift_assignments.status = 'deployed' "
     "WHERE shift_assignments.shift_assignment_id IS NULL"),
    # Pre-aggregation in a CTE, projected by the outer query.
    ("What is the total amount of all invoices?",
     "WITH t AS (SELECT SUM(total_amount) AS total FROM invoice_runs) "
     "SELECT total FROM t"),
    # Grain-warning repair: sum the line-level column, not the header.
    ("Total payroll by department",
     "SELECT users.department, SUM(payroll_lines.net_amount) AS t "
     "FROM payroll_runs JOIN payroll_lines "
     "ON payroll_lines.payroll_run_id = payroll_runs.payroll_run_id "
     "JOIN users ON payroll_lines.user_id = users.user_id "
     "GROUP BY users.department"),
])
def test_correct_sql_passes(question, sql):
    result = _verify(question, sql)
    assert result.ok, result.feedback
    assert result.llm_calls == 0


# ---------------------------------------------------------------------------
# Status semantics + filters
# ---------------------------------------------------------------------------
def test_wrong_status_value_caught():
    result = _verify(
        "How many active guards are there?",
        "SELECT COUNT(*) AS n FROM users WHERE role_id = 3 AND status = 0")
    assert not result.ok and "wrong_filter_value" in _codes(result)
    assert "users.status = 1" in result.feedback


def test_missing_filter_caught():
    result = _verify(
        "How many guards are currently deployed?",
        "SELECT COUNT(DISTINCT users.user_id) AS n FROM shift_assignments "
        "JOIN users ON shift_assignments.user_id = users.user_id "
        "WHERE shift_assignments.status = 'deployed' AND users.role_id = 3")
    assert not result.ok and "missing_filter" in _codes(result)
    assert "users.status = 1" in result.feedback


def test_employment_status_proxy_for_employed_caught():
    # employment_status='active' excludes probation and never overrides
    # users.status — the confirmed-semantics trap.
    result = _verify(
        "How many active guards are there?",
        "SELECT COUNT(*) AS n FROM users WHERE role_id = 3 "
        "AND employment_status = 'active'")
    assert not result.ok
    assert "wrong_status_semantics" in _codes(result)
    assert "probation" in result.feedback


def test_former_employee_status_one_caught():
    result = _verify(
        "How many former employees are there?",
        "SELECT COUNT(*) AS n FROM users WHERE status = 1")
    assert not result.ok and "wrong_filter_value" in _codes(result)


def test_active_site_numeric_status_caught():
    # sites.status is the string vocabulary 'open', not the numeric rule.
    result = _verify(
        "List active sites",
        "SELECT sites.name FROM sites WHERE sites.status = 1")
    assert not result.ok and "wrong_filter_value" in _codes(result)
    assert "'open'" in result.feedback


def test_unexpected_status_filter_caught():
    result = _verify(
        "List all employees",
        "SELECT users.name FROM users WHERE users.status = 1")
    assert not result.ok and "unexpected_status_filter" in _codes(result)


def test_synthetic_status_filter_caught():
    result = _verify(
        "What is the total amount of all invoices?",
        "SELECT SUM(total_amount) AS t FROM invoice_runs "
        "WHERE status = 'synthetic_01'")
    assert not result.ok and "synthetic_status_filter" in _codes(result)


# ---------------------------------------------------------------------------
# Aggregation intent + fan-out
# ---------------------------------------------------------------------------
def test_count_instead_of_sum_caught():
    result = _verify(
        "What is the total amount of all invoices?",
        "SELECT COUNT(*) AS n FROM invoice_runs")
    assert not result.ok and "wrong_aggregation" in _codes(result)
    assert "SUM(invoice_runs.total_amount)" in result.feedback


def test_list_instead_of_count_caught():
    result = _verify(
        "How many active guards are there?",
        "SELECT users.name FROM users WHERE role_id = 3 AND status = 1")
    assert not result.ok and "wrong_aggregation" in _codes(result)


def test_missing_count_distinct_caught():
    result = _verify(
        "How many guards are currently deployed?",
        "SELECT COUNT(*) AS n FROM shift_assignments "
        "JOIN users ON shift_assignments.user_id = users.user_id "
        "WHERE shift_assignments.status = 'deployed' AND users.status = 1 "
        "AND users.role_id = 3")
    assert not result.ok and "missing_count_distinct" in _codes(result)


def test_fan_out_sum_through_child_table_caught():
    result = _verify(
        "Total invoice amount by customer",
        "SELECT customers.name, SUM(invoice_runs.total_amount) AS total "
        "FROM invoice_runs JOIN invoice_lines "
        "ON invoice_lines.invoice_run_id = invoice_runs.invoice_run_id "
        "JOIN customers ON invoice_runs.customer_id = customers.customer_id "
        "GROUP BY customers.name")
    assert not result.ok and "fan_out_duplication" in _codes(result)


def test_fan_out_count_through_child_table_caught():
    result = _verify(
        "How many sites are there?",
        "SELECT COUNT(*) AS n FROM sites "
        "JOIN shifts ON shifts.site_id = sites.site_id")
    assert not result.ok and "fan_out_duplication" in _codes(result)
    assert "COUNT(DISTINCT sites.site_id)" in result.feedback


def test_header_total_summed_through_lines_caught():
    result = _verify(
        "Total payroll by department",
        "SELECT users.department, SUM(payroll_runs.total_net) AS t "
        "FROM payroll_runs JOIN payroll_lines "
        "ON payroll_lines.payroll_run_id = payroll_runs.payroll_run_id "
        "JOIN users ON payroll_lines.user_id = users.user_id "
        "GROUP BY users.department")
    assert not result.ok and "fan_out_duplication" in _codes(result)


# ---------------------------------------------------------------------------
# Joins + group-by shape
# ---------------------------------------------------------------------------
def test_wrong_join_columns_caught():
    result = _verify(
        "Show employee count by role",
        "SELECT roles.name, COUNT(*) AS n FROM users "
        "JOIN roles ON users.role_id = roles.name GROUP BY roles.name")
    assert not result.ok and "wrong_join_columns" in _codes(result)


def test_unplanned_bridge_table_caught():
    # Deployed-at-site through attendance instead of shifts: filters to
    # guards who happen to have attendance rows.
    result = _verify(
        "List guards deployed at the Harbor Mall site",
        "SELECT users.name FROM shift_assignments "
        "JOIN users ON shift_assignments.user_id = users.user_id "
        "JOIN attendance_records "
        "ON attendance_records.user_id = users.user_id "
        "JOIN sites ON attendance_records.site_id = sites.site_id "
        "WHERE shift_assignments.status = 'deployed' AND users.status = 1 "
        "AND users.role_id = 3 AND sites.name = 'Harbor Mall'")
    assert not result.ok
    assert "unexpected_table_join" in _codes(result)
    assert "missing_table" in _codes(result)


def test_group_by_id_instead_of_name_caught():
    result = _verify(
        "Show employee count by role",
        "SELECT roles.role_id, roles.name, COUNT(*) AS n FROM users "
        "JOIN roles ON users.role_id = roles.role_id "
        "GROUP BY roles.role_id")
    assert not result.ok and "wrong_group_by" in _codes(result)
    assert "roles.name" in result.feedback


def test_missing_group_by_caught():
    result = _verify(
        "Show employee count by role",
        "SELECT COUNT(*) AS n FROM users "
        "JOIN roles ON users.role_id = roles.role_id")
    assert not result.ok and "missing_group_by" in _codes(result)


def test_zero_count_groups_caught_when_not_asked():
    result = _verify(
        "Show employee count by role",
        "SELECT roles.name, COUNT(users.user_id) AS n FROM roles "
        "LEFT JOIN users ON users.role_id = roles.role_id "
        "GROUP BY roles.name")
    assert not result.ok and "zero_count_groups" in _codes(result)


def test_unexpected_group_by_on_single_total_caught():
    result = _verify(
        "How many active guards are there?",
        "SELECT users.department, COUNT(*) AS n FROM users "
        "WHERE role_id = 3 AND status = 1 GROUP BY users.department")
    assert not result.ok and "unexpected_group_by" in _codes(result)


def test_top_n_without_limit_and_order_caught():
    result = _verify(
        "Top 5 sites by attendance count",
        "SELECT sites.name, COUNT(*) AS n FROM attendance_records "
        "JOIN sites ON attendance_records.site_id = sites.site_id "
        "GROUP BY sites.name")
    assert not result.ok
    assert "wrong_limit" in _codes(result)
    assert "missing_order_by" in _codes(result)


# ---------------------------------------------------------------------------
# Anti-join + negation
# ---------------------------------------------------------------------------
def test_missing_anti_join_inner_join_caught():
    result = _verify(
        "Which shifts have no guard assigned yet?",
        "SELECT shifts.name FROM shifts JOIN shift_assignments "
        "ON shift_assignments.shift_id = shifts.shift_id")
    assert not result.ok and "missing_anti_join" in _codes(result)
    assert "opposite" in result.feedback


def test_not_deployed_counting_assignments_caught():
    # Planner falls back on this negation; question-grounded checks bind.
    result = _verify(
        "How many guards are not deployed?",
        "SELECT COUNT(DISTINCT user_id) AS n FROM shift_assignments")
    assert not result.ok and "missing_anti_join" in _codes(result)


def test_not_deployed_positive_filter_caught():
    result = _verify(
        "How many guards are not deployed?",
        "SELECT COUNT(DISTINCT users.user_id) AS n FROM users "
        "JOIN shift_assignments "
        "ON shift_assignments.user_id = users.user_id "
        "WHERE users.role_id = 3 "
        "AND shift_assignments.status = 'deployed'")
    assert not result.ok and "negation_ignored" in _codes(result)


def test_not_pending_positive_filter_caught():
    result = _verify(
        "How many leave requests are not pending?",
        "SELECT COUNT(*) AS n FROM leave_requests WHERE status = 'pending'")
    assert not result.ok and "negation_ignored" in _codes(result)


# ---------------------------------------------------------------------------
# Date / number grounding
# ---------------------------------------------------------------------------
def test_wrong_month_caught():
    result = _verify(
        "How many attendance records were recorded in October 2026?",
        "SELECT COUNT(*) AS n FROM attendance_records "
        "WHERE work_date BETWEEN '2026-09-01' AND '2026-09-30'")
    assert not result.ok
    assert "missing_filter" in _codes(result)
    assert "date_filter_mismatch" in _codes(result)


def test_invented_number_threshold_caught():
    result = _verify(
        "How many employees have more than 5 days of leave?",
        "SELECT COUNT(*) AS n FROM leave_balances WHERE balance_days > 10")
    assert not result.ok and "unexpected_number_filter" in _codes(result)


def test_question_number_threshold_passes():
    result = _verify(
        "How many employees have more than 5 days of leave?",
        "SELECT COUNT(*) AS n FROM leave_balances WHERE balance_days > 5")
    assert result.ok, result.feedback


# ---------------------------------------------------------------------------
# Guard row scope + sensitive columns
# ---------------------------------------------------------------------------
def test_guard_scope_present_passes():
    result = _verify(
        "How many attendance records do I have?",
        "SELECT COUNT(*) AS n FROM attendance_records WHERE user_id = 3",
        role=Role.guard, business_user_id=3)
    assert result.ok, result.feedback


def test_guard_scope_missing_caught():
    result = _verify(
        "How many attendance records do I have?",
        "SELECT COUNT(*) AS n FROM attendance_records",
        role=Role.guard, business_user_id=3)
    assert not result.ok and "guard_row_scope" in _codes(result)


def test_guard_scope_wrong_user_caught():
    result = _verify(
        "How many attendance records do I have?",
        "SELECT COUNT(*) AS n FROM attendance_records WHERE user_id = 4",
        role=Role.guard, business_user_id=3)
    assert not result.ok and "guard_row_scope" in _codes(result)


def test_guard_unlinked_is_terminal():
    result = _verify(
        "How many attendance records do I have?",
        "SELECT COUNT(*) AS n FROM attendance_records WHERE user_id = 3",
        role=Role.guard, business_user_id=None)
    assert not result.ok and result.terminal


def test_sensitive_column_is_terminal():
    result = _verify(
        "List guards",
        "SELECT users.name, users.passport_number FROM users "
        "WHERE users.role_id = 3")
    assert not result.ok and result.terminal
    assert "sensitive_column" in _codes(result)


# ---------------------------------------------------------------------------
# Engine integration: bounded correction, never execute wrong SQL
# ---------------------------------------------------------------------------
class _SequenceGateway:
    def __init__(self, sqls: list[str]):
        self.sqls = sqls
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


def _engine(monkeypatch, sqls):
    gateway = _SequenceGateway(sqls)
    executed: list[str] = []

    def fake_execute(sql, **kw):
        # Ignore representative-value sampling queries; record only the
        # generated query executions.
        if not sql.startswith("SELECT DISTINCT `"):
            executed.append(sql)
        return ExecutionResult(rows=[{"n": 1}], columns=["n"], row_count=1)

    monkeypatch.setattr(engine_module, "execute_sql", fake_execute)
    return TextToSQLEngine(gateway=gateway), gateway, executed  # type: ignore[arg-type]


def test_engine_correction_loop_repairs_semantic_mismatch(monkeypatch):
    engine, gateway, executed = _engine(monkeypatch, [
        # Wrong: status = 0 counts guards who LEFT.
        "SELECT COUNT(*) AS n FROM users WHERE role_id = 3 AND status = 0",
        "SELECT COUNT(*) AS n FROM users WHERE role_id = 3 AND status = 1",
    ])
    outcome = engine.ask("How many active guards are there?",
                         role=Role.admin)
    assert outcome.status == "ok", outcome.error
    assert outcome.attempts == 2
    # The wrong query was never executed; only the repaired one was.
    assert executed == [
        "SELECT COUNT(*) AS n FROM users WHERE role_id = 3 AND status = 1"]
    # Specific feedback reached the model verbatim.
    correction_prompt = gateway.calls[1][-1]["content"]
    assert "semantic verification failed" in correction_prompt
    assert "users.status = 1" in correction_prompt
    assert outcome.usage["semantic_verifier_llm_calls"] == 0
    assert outcome.usage["semantic_verification_ok"] is True
    assert outcome.verification["semantic"]["ok"] is True


def test_engine_fails_honestly_when_correction_exhausted(monkeypatch):
    wrong = ("SELECT COUNT(*) AS n FROM users "
             "WHERE role_id = 3 AND status = 0")
    engine, gateway, executed = _engine(monkeypatch, [wrong])
    outcome = engine.ask("How many active guards are there?",
                         role=Role.admin)
    assert outcome.status == "error"
    assert outcome.attempts == 3  # 1 + bounded 2 corrections
    assert executed == []  # wrong SQL never executed, no wrong answer
    assert "semantic verification" in (outcome.error or "")
    assert outcome.usage["semantic_verification_ok"] is False


def test_engine_correct_first_attempt_no_extra_llm_calls(monkeypatch):
    engine, gateway, executed = _engine(monkeypatch, [
        "SELECT COUNT(*) AS n FROM users WHERE role_id = 3 AND status = 1",
    ])
    outcome = engine.ask("How many active guards are there?",
                         role=Role.admin)
    assert outcome.status == "ok", outcome.error
    assert outcome.attempts == 1
    assert len(gateway.calls) == 1  # verifier added zero LLM calls
    assert outcome.usage["llm_calls"] == 1
