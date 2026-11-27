from pathlib import Path

from olist_risk import pipeline
from olist_risk.constants import PROCESSED_SQL, PROCESSED_TABLES, SCHEMAS_SQL
from olist_risk.sql_files import read_sql


class FakeRunner:
    def __init__(self):
        self.scripts = []
        self.queries = []

    def execute_script(self, sql):
        self.scripts.append(sql)

    def fetch_row(self, sql):
        self.queries.append(sql)
        return (len(self.queries) * 10,)


def test_init_database_runs_the_schema_script():
    runner = FakeRunner()
    pipeline.init_database(runner)
    assert runner.scripts == [read_sql(SCHEMAS_SQL)]


def test_build_processed_runs_the_build_script():
    runner = FakeRunner()
    pipeline.build_processed(runner)
    assert runner.scripts == [read_sql(PROCESSED_SQL)]


def test_processed_row_counts_queries_every_processed_table():
    runner = FakeRunner()
    counts = pipeline.processed_row_counts(runner)
    assert list(counts) == list(PROCESSED_TABLES)
    assert counts[PROCESSED_TABLES[0]] == 10
    assert len(runner.queries) == len(PROCESSED_TABLES)
    assert all(query.startswith("SELECT count(*) FROM processed.") for query in runner.queries)


def test_validate_returns_one_result_per_check():
    results = pipeline.validate(FakeRunner())
    assert results
    assert all(result.value >= 0 for result in results)


def test_pipeline_module_stays_framework_free():
    source = Path(pipeline.__file__).read_text(encoding="utf-8")
    for forbidden in ("pandas", "sqlalchemy", "psycopg"):
        assert f"import {forbidden}" not in source
        assert f"from {forbidden}" not in source
