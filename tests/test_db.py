import pytest

from olist_risk.db import DatabaseError, validate_database_name


def test_plain_identifiers_are_valid_database_names():
    for name in ("mlflow", "olist_test", "_tmp1", "A" * 63):
        assert validate_database_name(name) == name


def test_unsafe_database_names_are_rejected():
    for name in ("", "1abc", "my db", 'x"; DROP DATABASE olist; --', "a-b", "A" * 64):
        with pytest.raises(DatabaseError, match="invalid database name"):
            validate_database_name(name)
