"""Preprocessing. Part of the model pipeline, so training and serving apply the same steps."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from olist_risk.features import CATEGORICAL_FEATURES, FEATURE_COLUMNS, NUMERIC_FEATURES


def split_columns(features: Sequence[str]) -> tuple[list[str], list[str]]:
    """The numeric and the categorical columns among ``features``, in the given order."""
    numeric = [name for name in features if name in NUMERIC_FEATURES]
    categorical = [name for name in features if name in CATEGORICAL_FEATURES]
    return numeric, categorical


def baseline_preprocessor(features: Sequence[str] = FEATURE_COLUMNS) -> ColumnTransformer:
    """For linear models: impute (with missing-value flags), scale, one-hot encode."""
    numeric = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
            ("scale", StandardScaler()),
        ]
    )
    categorical = Pipeline(
        [
            ("impute", SimpleImputer(strategy="constant", fill_value="missing")),
            (
                "onehot",
                OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=100),
            ),
        ]
    )
    numeric_columns, categorical_columns = split_columns(features)
    return ColumnTransformer(
        [
            ("num", numeric, numeric_columns),
            ("cat", categorical, categorical_columns),
        ]
    )


def gbm_preprocessor(features: Sequence[str] = FEATURE_COLUMNS) -> ColumnTransformer:
    """For gradient boosting: numbers pass through (NaN is handled natively), categories
    become integer codes (unknown and missing -> -1, which LightGBM treats as missing)."""
    ordinal = OrdinalEncoder(
        handle_unknown="use_encoded_value",
        unknown_value=-1,
        encoded_missing_value=-1,
        dtype=np.int32,
    )
    numeric_columns, categorical_columns = split_columns(features)
    transformer = ColumnTransformer(
        [
            ("num", "passthrough", numeric_columns),
            ("cat", ordinal, categorical_columns),
        ],
        verbose_feature_names_out=False,
    )
    return transformer.set_output(transform="pandas")
