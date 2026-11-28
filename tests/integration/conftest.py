"""Fixtures for integration tests: a real PostgreSQL, but only the separate test database.

The tests never touch the real database: connections always go through
``DatabaseSettings.for_tests()``, and every reset asserts the current database name first.
They are skipped unless POSTGRES_HOST is set (in the environment or in .env).
"""

from __future__ import annotations

import csv
import os
from pathlib import Path

import pytest

from olist_risk.db import PsycopgRunner, connect
from olist_risk.ingest.specs import RAW_TABLES
from olist_risk.settings import DatabaseSettings, Settings, load_dotenv

ROOT = Path(__file__).resolve().parents[2]

# A tiny dataset with the same quirks as the real one:
# - zip prefixes without leading zeros ("1046"), one customer zip with no geolocation
# - geolocation points that are duplicated, and one outside Brazil
# - quoted empty strings, a review with a comma, a newline and accents
# - a product with only empty fields and a category missing from the translation
# - a cancelled order, a delivered order without delivery date, a duplicated review_id
# fmt: off
ROWS: dict[str, list[tuple[str, ...]]] = {
    "customers": [
        ("c1", "u1", "1046", "sao paulo", "SP"),
        ("c2", "u2", "14409", "franca", "SP"),
        ("c3", "u3", "99999", "manaus", "AM"),
    ],
    "sellers": [
        ("s1", "13023", "campinas", "SP"),
        ("s2", "1046", "sao paulo", "SP"),
    ],
    "geolocation": [
        ("1046", "-23.55", "-46.63", "sao paulo", "SP"),
        ("01046", "-23.57", "-46.65", "são paulo", "SP"),
        ("1046", "40.0", "-3.0", "madrid", "SP"),
        ("14409", "-20.5", "-47.4", "franca", "SP"),
        ("14409", "-20.6", "-47.5", "franca", "SP"),
        ("13023", "-22.9", "-47.06", "campinas", "SP"),
    ],
    "products": [
        ("p1", "perfumaria", "40", "287", "1", "225", "16", "10", "14"),
        ("p2", "", "", "", "", "", "", "", ""),
        ("p3", "categoria_desconhecida", "20", "100", "2", "500", "20", "10", "15"),
    ],
    "product_category_translation": [
        ("perfumaria", "perfumery"),
        ("cama_mesa_banho", "bed_bath_table"),
    ],
    "orders": [
        (
            "o1", "c1", "delivered", "2018-01-01 10:00:00", "2018-01-01 10:10:00",
            "2018-01-03 09:00:00", "2018-01-10 15:00:00", "2018-01-15 00:00:00",
        ),
        (
            "o2", "c2", "delivered", "2018-02-01 08:00:00", "2018-02-01 08:30:00",
            "2018-02-02 09:00:00", "2018-02-20 12:00:00", "2018-02-10 00:00:00",
        ),
        ("o3", "c3", "canceled", "2018-03-01 12:00:00", "", "", "", "2018-03-20 00:00:00"),
        (
            "o4", "c1", "delivered", "2018-04-01 12:00:00", "2018-04-01 12:20:00",
            "2018-04-02 09:00:00", "", "2018-04-20 00:00:00",
        ),
    ],
    "order_items": [
        ("o1", "1", "p1", "s1", "2018-01-05 10:00:00", "58.90", "13.29"),
        ("o1", "2", "p1", "s1", "2018-01-05 10:00:00", "58.90", "13.29"),
        ("o2", "1", "p2", "s2", "2018-02-05 10:00:00", "120.00", "20.50"),
        ("o4", "1", "p3", "s1", "2018-04-05 10:00:00", "35.00", "8.10"),
    ],
    "order_payments": [
        ("o1", "1", "credit_card", "2", "100.00"),
        ("o1", "2", "voucher", "1", "18.88"),
        ("o2", "1", "boleto", "1", "140.50"),
        ("o3", "1", "credit_card", "1", "50.00"),
        ("o4", "1", "credit_card", "3", "43.10"),
    ],
    "order_reviews": [
        ("r1", "o1", "5", "", "Chegou rápido, não tenho reclamações.",
         "2018-01-11 00:00:00", "2018-01-12 10:00:00"),
        ("r2", "o2", "1", "atraso", "Chegou tarde,\nnão gostei",
         "2018-02-21 00:00:00", "2018-02-22 09:00:00"),
        ("r2", "o4", "3", "", "", "2018-04-25 00:00:00", "2018-04-26 08:00:00"),
    ],
}
# fmt: on


@pytest.fixture(scope="session")
def test_db() -> DatabaseSettings:
    pytest.importorskip("psycopg")
    env = dict(os.environ)
    load_dotenv(ROOT / ".env", env)
    if "POSTGRES_HOST" not in env:
        pytest.skip("POSTGRES_HOST is not set; skipping integration tests")
    settings = Settings.from_env(env).database
    if not settings.password:
        pytest.skip("POSTGRES_PASSWORD is not set; skipping integration tests")
    return settings


@pytest.fixture(scope="session")
def test_conn(test_db):
    import psycopg

    with psycopg.connect(test_db.connection_url(), autocommit=True) as admin:
        exists = admin.execute(
            "SELECT 1 FROM pg_database WHERE datname = %s", (test_db.test_name,)
        ).fetchone()
        if not exists:
            admin.execute(f'CREATE DATABASE "{test_db.test_name}"')
    with connect(test_db.for_tests()) as conn:
        yield conn


@pytest.fixture
def conn(test_conn, test_db):
    """A clean test database: raw, processed and features schemas dropped before every test."""
    test_conn.rollback()
    current = test_conn.execute("SELECT current_database()").fetchone()[0]
    assert current == test_db.test_name
    assert current != test_db.name
    test_conn.execute("DROP SCHEMA IF EXISTS raw CASCADE")
    test_conn.execute("DROP SCHEMA IF EXISTS processed CASCADE")
    test_conn.execute("DROP SCHEMA IF EXISTS features CASCADE")
    test_conn.commit()
    return test_conn


@pytest.fixture
def runner(conn):
    return PsycopgRunner(conn)


@pytest.fixture
def expected_raw_counts() -> dict[str, int]:
    return {name: len(rows) for name, rows in ROWS.items()}


@pytest.fixture
def olist_dir(tmp_path) -> Path:
    """Write the tiny dataset as CSV files that look like the real ones (all fields quoted)."""
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    for spec in RAW_TABLES:
        with (raw_dir / spec.filename).open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle, quoting=csv.QUOTE_ALL)
            writer.writerow(spec.columns)
            writer.writerows(ROWS[spec.name])
    return raw_dir
