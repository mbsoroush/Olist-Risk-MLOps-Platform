"""Reading the feature table into DataFrames and splitting it by the ``split`` column."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from olist_risk.features import (
    ALL_COLUMNS,
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    NUMERIC_FEATURES,
    SPLITS,
    TARGET,
    assert_no_leakage,
)
from olist_risk.training.config import TrainingError


class DataError(TrainingError):
    """The feature table does not look usable for training."""


@dataclass(frozen=True)
class SplitData:
    """One split: model inputs (only declared features), labels and order ids."""

    name: str
    X: pd.DataFrame
    y: np.ndarray
    order_ids: np.ndarray
    purchase_ts: np.ndarray

    def __len__(self) -> int:
        return len(self.y)

    def subset(self, mask: np.ndarray) -> SplitData:
        """The rows where ``mask`` is True, with a fresh index."""
        mask = np.asarray(mask, dtype=bool)
        return SplitData(
            name=self.name,
            X=self.X.loc[mask].reset_index(drop=True),
            y=self.y[mask],
            order_ids=self.order_ids[mask],
            purchase_ts=self.purchase_ts[mask],
        )


@dataclass(frozen=True)
class Frames:
    train: SplitData
    valid: SplitData
    test: SplitData


def fetch_feature_frame(conn: Any) -> pd.DataFrame:
    """Load all labeled rows of ``features.order_features`` ordered by purchase time."""
    columns = ", ".join(ALL_COLUMNS)
    sql = (
        f"SELECT {columns} FROM features.order_features "
        f"WHERE {TARGET} IS NOT NULL ORDER BY purchase_ts, order_id"
    )
    with conn.cursor() as cur:
        cur.execute(sql)
        names = [column.name for column in cur.description]
        rows = cur.fetchall()
    if not rows:
        raise DataError("features.order_features has no labeled rows; run `make features`")
    return coerce_types(pd.DataFrame(rows, columns=names))


def coerce_types(frame: pd.DataFrame) -> pd.DataFrame:
    """Numbers become float64 (None -> NaN); categories become objects with NaN for missing."""
    out = frame.copy()
    for column in NUMERIC_FEATURES:
        out[column] = pd.to_numeric(out[column], errors="coerce").astype("float64")
    for column in CATEGORICAL_FEATURES:
        series = out[column].astype(object)
        out[column] = series.where(series.notna(), np.nan)
    out[TARGET] = out[TARGET].astype(int)
    return out


def to_split_data(frame: pd.DataFrame, name: str) -> SplitData:
    """Model inputs (declared features only), labels and ids of a labeled frame."""
    assert_no_leakage(FEATURE_COLUMNS)
    part = frame.reset_index(drop=True)
    return SplitData(
        name=name,
        X=part[list(FEATURE_COLUMNS)].copy(),
        y=part[TARGET].to_numpy(dtype=int),
        order_ids=part["order_id"].to_numpy(),
        purchase_ts=part["purchase_ts"].to_numpy(),
    )


def split_frames(frame: pd.DataFrame) -> Frames:
    """Cut the table into train/validation/test. Inputs contain declared features only."""
    parts: dict[str, SplitData] = {}
    for split in SPLITS:
        subset = frame[frame["split"] == split]
        if subset.empty:
            raise DataError(f"split {split!r} has no labeled rows")
        parts[split] = to_split_data(subset, split)
    return Frames(train=parts["train"], valid=parts["validation"], test=parts["test"])


def fetch_lineage(conn: Any) -> dict[str, Any]:
    """Which source files and which feature build the training data came from."""
    lineage: dict[str, Any] = {"raw_files": [], "feature_build": None}
    with conn.cursor() as cur:
        cur.execute(
            "SELECT DISTINCT ON (table_name) table_name, source_file, file_sha256, row_count, "
            "loaded_at FROM raw.load_log ORDER BY table_name, id DESC"
        )
        for table, source, digest, rows, loaded_at in cur.fetchall():
            lineage["raw_files"].append(
                {
                    "table": table,
                    "file": source,
                    "sha256": digest,
                    "rows": int(rows),
                    "loaded_at": str(loaded_at),
                }
            )
        cur.execute(
            "SELECT feature_version, n_rows, n_labeled, n_late, built_at "
            "FROM features.build_log ORDER BY id DESC LIMIT 1"
        )
        row = cur.fetchone()
        if row:
            lineage["feature_build"] = {
                "feature_version": row[0],
                "n_rows": int(row[1]),
                "n_labeled": int(row[2]),
                "n_late": int(row[3]),
                "built_at": str(row[4]),
            }
    return lineage
