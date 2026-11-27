import pytest

from olist_risk.sql_utils import SqlSplitError, split_statements


def test_splits_on_semicolons_and_trims():
    assert split_statements("SELECT 1;\n\nSELECT 2;") == ["SELECT 1", "SELECT 2"]


def test_last_statement_without_semicolon_is_kept():
    assert split_statements("SELECT 1; SELECT 2") == ["SELECT 1", "SELECT 2"]


def test_empty_and_whitespace_scripts_give_no_statements():
    assert split_statements("") == []
    assert split_statements("  \n ; ;  ") == []


def test_line_comments_are_dropped_even_with_quotes_and_semicolons():
    script = "-- it's a comment; with a semicolon\nSELECT 1; -- trailing\nSELECT 2;"
    assert split_statements(script) == ["SELECT 1", "SELECT 2"]


def test_block_comments_are_dropped():
    assert split_statements("SELECT /* a; b */ 1;") == ["SELECT   1"]


def test_semicolons_inside_strings_do_not_split():
    assert split_statements("SELECT 'a;b'; SELECT 2;") == ["SELECT 'a;b'", "SELECT 2"]


def test_escaped_quotes_inside_strings():
    assert split_statements("SELECT 'it''s; fine'; SELECT 2;") == [
        "SELECT 'it''s; fine'",
        "SELECT 2",
    ]


def test_double_quoted_identifiers_may_contain_semicolons():
    assert split_statements('SELECT 1 AS "a;b"; SELECT 2;') == ['SELECT 1 AS "a;b"', "SELECT 2"]


def test_dashes_inside_strings_are_not_comments():
    assert split_statements("SELECT '--not a comment'; SELECT 2;") == [
        "SELECT '--not a comment'",
        "SELECT 2",
    ]


def test_dollar_quoting_is_rejected():
    with pytest.raises(SqlSplitError, match="dollar"):
        split_statements("DO $$ BEGIN NULL; END $$;")
    with pytest.raises(SqlSplitError, match="dollar"):
        split_statements("SELECT $tag$x$tag$;")


def test_unterminated_constructs_are_rejected():
    with pytest.raises(SqlSplitError, match="unterminated"):
        split_statements("SELECT 'oops;")
    with pytest.raises(SqlSplitError, match="unterminated"):
        split_statements("SELECT /* oops")
