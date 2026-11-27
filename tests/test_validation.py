from olist_risk.sql_utils import split_statements
from olist_risk.validation import (
    CHECKS,
    ERROR,
    WARN,
    Check,
    format_report,
    has_errors,
    run_checks,
)


class FakeRunner:
    def __init__(self, values=None):
        self.values = values or {}
        self.queries = []

    def execute_script(self, sql):
        raise AssertionError("validation must only read")

    def fetch_row(self, sql):
        self.queries.append(sql)
        return (self.values.get(sql, 0),)


def _by_name(results):
    return {result.check.name: result for result in results}


def test_check_names_are_unique_and_severities_valid():
    names = [check.name for check in CHECKS]
    assert len(names) == len(set(names))
    assert {check.severity for check in CHECKS} <= {ERROR, WARN}
    assert any(check.severity == ERROR for check in CHECKS)
    assert any(check.severity == WARN for check in CHECKS)


def test_every_check_is_a_single_read_only_statement():
    for check in CHECKS:
        statements = split_statements(check.sql)
        assert len(statements) == 1, check.name
        assert statements[0].upper().startswith("SELECT"), check.name


def test_run_checks_runs_every_query_and_reads_the_first_column():
    runner = FakeRunner({CHECKS[2].sql: 7})
    results = run_checks(runner)
    assert len(results) == len(CHECKS)
    assert runner.queries == [check.sql for check in CHECKS]
    assert results[2].value == 7
    assert not results[2].passed
    assert results[0].passed


def test_run_checks_treats_a_missing_row_or_null_as_zero():
    class NoRows:
        def fetch_row(self, sql):
            return None

    class NullRow:
        def fetch_row(self, sql):
            return (None,)

    assert all(result.passed for result in run_checks(NoRows()))
    assert all(result.passed for result in run_checks(NullRow()))


def test_only_failing_error_checks_count_as_errors():
    error_check = next(check for check in CHECKS if check.severity == ERROR)
    warn_check = next(check for check in CHECKS if check.severity == WARN)
    assert not has_errors(run_checks(FakeRunner()))
    assert not has_errors(run_checks(FakeRunner({warn_check.sql: 5})))
    assert has_errors(run_checks(FakeRunner({error_check.sql: 1})))


def test_report_marks_pass_warn_and_fail():
    error_check = Check("e", ERROR, "an error rule", "SELECT 1")
    warn_check = Check("w", WARN, "a warning rule", "SELECT 1")
    ok_check = Check("ok", ERROR, "a fine rule", "SELECT 0")
    runner = FakeRunner({"SELECT 1": 3, "SELECT 0": 0})
    report = format_report(run_checks(runner, (error_check, warn_check, ok_check)))
    lines = report.splitlines()
    assert lines[0].startswith("[FAIL] e")
    assert lines[1].startswith("[WARN] w")
    assert lines[2].startswith("[PASS] ok")
    assert "3 checks: 1 failed, 1 with warnings" in report
