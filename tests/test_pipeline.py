from pathlib import Path

from olist_risk import pipeline
from olist_risk.constants import FEATURES_SQL, PROCESSED_SQL, PROCESSED_TABLES, SCHEMAS_SQL
from olist_risk.features import SPLITS
from olist_risk.sql_files import read_sql
from olist_risk.validation import CHECKS, FEATURE_CHECKS


class FakeRunner:
    def __init__(self, row=None):
        self.scripts = []
        self.queries = []
        self.row = row

    def execute_script(self, sql):
        self.scripts.append(sql)

    def fetch_row(self, sql):
        self.queries.append(sql)
        if self.row is not None:
            return self.row
        return (len(self.queries) * 10,)


def test_init_database_runs_the_schema_script():
    runner = FakeRunner()
    pipeline.init_database(runner)
    assert runner.scripts == [read_sql(SCHEMAS_SQL)]


def test_build_processed_runs_the_build_script():
    runner = FakeRunner()
    pipeline.build_processed(runner)
    assert runner.scripts == [read_sql(PROCESSED_SQL)]


def test_build_features_runs_the_feature_script():
    runner = FakeRunner()
    pipeline.build_features(runner)
    assert runner.scripts == [read_sql(FEATURES_SQL)]


def test_processed_row_counts_queries_every_processed_table():
    runner = FakeRunner()
    counts = pipeline.processed_row_counts(runner)
    assert list(counts) == list(PROCESSED_TABLES)
    assert counts[PROCESSED_TABLES[0]] == 10
    assert len(runner.queries) == len(PROCESSED_TABLES)
    assert all(query.startswith("SELECT count(*) FROM processed.") for query in runner.queries)


def test_feature_summary_has_one_entry_per_split():
    runner = FakeRunner(row=(100, 90, 0.08))
    summaries = pipeline.feature_summary(runner)
    assert [item.split for item in summaries] == list(SPLITS)
    assert summaries[0].rows == 100
    assert summaries[0].labeled == 90
    assert summaries[0].late_rate == 0.08
    for split, query in zip(SPLITS, runner.queries, strict=True):
        assert f"split = '{split}'" in query
        assert "features.order_features" in query


def test_feature_summary_handles_an_empty_split():
    summaries = pipeline.feature_summary(FakeRunner(row=(0, 0, None)))
    assert all(item.late_rate is None for item in summaries)


def test_validate_can_include_or_skip_the_feature_checks():
    assert len(pipeline.validate(FakeRunner(), include_features=False)) == len(CHECKS)
    both = len(CHECKS) + len(FEATURE_CHECKS)
    assert len(pipeline.validate(FakeRunner(), include_features=True)) == both


def test_validate_detects_whether_the_feature_table_exists():
    exists = pipeline.validate(FakeRunner())
    missing = pipeline.validate(FakeRunner(row=(False,)))
    assert len(exists) == len(CHECKS) + len(FEATURE_CHECKS)
    assert len(missing) == len(CHECKS)


def test_pipeline_module_stays_framework_free():
    source = Path(pipeline.__file__).read_text(encoding="utf-8")
    for forbidden in ("pandas", "sqlalchemy", "psycopg"):
        assert f"import {forbidden}" not in source
        assert f"from {forbidden}" not in source
