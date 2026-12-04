import numpy as np
import pandas as pd
import pytest

from olist_risk.features import ALL_COLUMNS, FEATURE_COLUMNS, LABEL_COLUMNS
from olist_risk.training.data import (
    DataError,
    coerce_types,
    fetch_feature_frame,
    fetch_lineage,
    split_frames,
)
from training_helpers import make_feature_frame


class _Column:
    def __init__(self, name):
        self.name = name


class FakeCursor:
    def __init__(self, results):
        self._results = list(results)
        self.description = None
        self.executed = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, sql, params=None):
        self.executed.append(sql)
        names, rows = self._results.pop(0)
        self.description = [_Column(name) for name in names]
        self._rows = rows

    def fetchall(self):
        return self._rows

    def fetchone(self):
        return self._rows[0] if self._rows else None


class FakeConnection:
    def __init__(self, results):
        self.cursor_obj = FakeCursor(results)

    def cursor(self):
        return self.cursor_obj


def test_coerce_types_makes_numbers_float_and_missing_categories_nan():
    frame = make_feature_frame(200)
    frame.loc[0, "distance_km"] = None
    frame.loc[1, "main_payment_type"] = None
    out = coerce_types(frame)
    assert out["distance_km"].dtype == np.float64
    assert np.isnan(out.loc[0, "distance_km"])
    assert pd.isna(out.loc[1, "main_payment_type"])
    assert out.loc[1, "main_payment_type"] is not None
    assert out["n_items"].dtype == np.float64


def test_split_frames_returns_three_splits_with_only_declared_features():
    frames = split_frames(coerce_types(make_feature_frame(1000)))
    assert (len(frames.train), len(frames.valid), len(frames.test)) == (600, 200, 200)
    for part in (frames.train, frames.valid, frames.test):
        assert list(part.X.columns) == list(FEATURE_COLUMNS)
        assert not set(LABEL_COLUMNS) & set(part.X.columns)
        assert part.y.shape == (len(part),)
        assert set(np.unique(part.y)) <= {0, 1}


def test_split_frames_keeps_the_time_order_of_the_splits():
    frame = coerce_types(make_feature_frame(1000))
    frames = split_frames(frame)
    by_id = frame.set_index("order_id")["purchase_ts"]
    assert by_id[frames.train.order_ids].max() < by_id[frames.valid.order_ids].min()
    assert by_id[frames.valid.order_ids].max() < by_id[frames.test.order_ids].min()


def test_split_frames_rejects_an_empty_split():
    frame = coerce_types(make_feature_frame(500))
    frame = frame[frame["split"] != "test"]
    with pytest.raises(DataError, match="test"):
        split_frames(frame)


def test_fetch_feature_frame_queries_labeled_rows_and_coerces_types():
    frame = make_feature_frame(5)
    rows = [tuple(row) for row in frame.itertuples(index=False, name=None)]
    conn = FakeConnection([(list(ALL_COLUMNS), rows)])
    out = fetch_feature_frame(conn)
    sql = conn.cursor_obj.executed[0]
    assert "FROM features.order_features" in sql
    assert "label_is_late IS NOT NULL" in sql
    assert "ORDER BY purchase_ts" in sql
    assert len(out) == 5
    assert out["promised_days"].dtype == np.float64


def test_fetch_feature_frame_rejects_an_empty_table():
    conn = FakeConnection([(list(ALL_COLUMNS), [])])
    with pytest.raises(DataError, match="make features"):
        fetch_feature_frame(conn)


def test_fetch_lineage_reports_files_and_the_feature_build():
    raw = [("orders", "olist_orders_dataset.csv", "abc", 99441, "2026-11-27")]
    build = [("v1", 98666, 96470, 7000, "2026-11-28")]
    conn = FakeConnection(
        [
            (["table_name", "source_file", "file_sha256", "row_count", "loaded_at"], raw),
            (["feature_version", "n_rows", "n_labeled", "n_late", "built_at"], build),
        ]
    )
    lineage = fetch_lineage(conn)
    assert lineage["raw_files"][0]["sha256"] == "abc"
    assert lineage["raw_files"][0]["rows"] == 99441
    assert lineage["feature_build"]["feature_version"] == "v1"
    assert lineage["feature_build"]["n_late"] == 7000
