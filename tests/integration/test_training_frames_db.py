"""Reading the feature table for training, against a real PostgreSQL."""

import pytest

from olist_risk.features import ALL_COLUMNS
from olist_risk.ingest.loader import load_raw
from olist_risk.ingest.specs import RAW_TABLES
from olist_risk.pipeline import build_features, build_processed, init_database

pytestmark = pytest.mark.integration


def test_feature_frame_and_lineage_come_straight_from_the_database(conn, runner, olist_dir):
    pytest.importorskip("pandas")
    from olist_risk.training.data import fetch_feature_frame, fetch_lineage

    init_database(runner)
    load_raw(conn, olist_dir)
    build_processed(runner)
    build_features(runner)

    frame = fetch_feature_frame(conn)
    assert list(frame.columns) == list(ALL_COLUMNS)
    assert set(frame["order_id"]) == {"o1", "o2"}  # only labeled orders
    assert frame["distance_km"].dtype == "float64"
    assert frame["label_is_late"].tolist() == [0, 1]

    lineage = fetch_lineage(conn)
    assert {item["table"] for item in lineage["raw_files"]} == {spec.name for spec in RAW_TABLES}
    assert all(len(item["sha256"]) == 64 for item in lineage["raw_files"])
    assert lineage["feature_build"]["feature_version"] == "v1"
    assert lineage["feature_build"]["n_rows"] == 3
