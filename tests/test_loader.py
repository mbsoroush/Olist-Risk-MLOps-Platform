import hashlib

import pytest

from olist_risk.ingest.loader import (
    IngestError,
    check_header,
    read_header,
    resolve_source,
    sha256_file,
)
from olist_risk.ingest.specs import get_spec

SELLERS_HEADER = '"seller_id","seller_zip_code_prefix","seller_city","seller_state"\n'


def test_read_header_handles_quotes_and_a_bom(tmp_path):
    path = tmp_path / "f.csv"
    path.write_bytes(b"\xef\xbb\xbf" + SELLERS_HEADER.encode("utf-8"))
    assert read_header(path) == [
        "seller_id",
        "seller_zip_code_prefix",
        "seller_city",
        "seller_state",
    ]


def test_check_header_accepts_the_expected_header(tmp_path):
    path = tmp_path / "olist_sellers_dataset.csv"
    path.write_text(SELLERS_HEADER + '"s1","13023","campinas","SP"\n', encoding="utf-8")
    check_header(path, get_spec("sellers"))


def test_check_header_rejects_a_different_header(tmp_path):
    path = tmp_path / "olist_sellers_dataset.csv"
    path.write_text('"id","zip"\n', encoding="utf-8")
    with pytest.raises(IngestError, match="unexpected header"):
        check_header(path, get_spec("sellers"))


def test_check_header_rejects_reordered_columns(tmp_path):
    path = tmp_path / "olist_sellers_dataset.csv"
    path.write_text("seller_zip_code_prefix,seller_id,seller_city,seller_state\n", encoding="utf-8")
    with pytest.raises(IngestError, match="unexpected header"):
        check_header(path, get_spec("sellers"))


def test_check_header_rejects_an_empty_file(tmp_path):
    path = tmp_path / "olist_sellers_dataset.csv"
    path.write_text("", encoding="utf-8")
    with pytest.raises(IngestError):
        check_header(path, get_spec("sellers"))


def test_resolve_source_explains_how_to_get_a_missing_file(tmp_path):
    with pytest.raises(IngestError, match="Kaggle"):
        resolve_source(tmp_path, get_spec("orders"))


def test_resolve_source_returns_the_path_when_the_file_exists(tmp_path):
    spec = get_spec("orders")
    (tmp_path / spec.filename).write_text("x", encoding="utf-8")
    assert resolve_source(tmp_path, spec) == tmp_path / spec.filename


def test_sha256_file_matches_hashlib_and_is_chunk_size_independent(tmp_path):
    path = tmp_path / "data.bin"
    payload = b"olist" * 1000
    path.write_bytes(payload)
    expected = hashlib.sha256(payload).hexdigest()
    assert sha256_file(path) == expected
    assert sha256_file(path, chunk_bytes=7) == expected
