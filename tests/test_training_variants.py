import pytest

from olist_risk.features import (
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    NUMERIC_FEATURES,
    assert_no_leakage,
)
from olist_risk.training.config import DEFAULT_MODELS, MODEL_KINDS
from olist_risk.training.variants import (
    CALENDAR_FEATURES,
    SELLER_HISTORY_FEATURES,
    VARIANTS,
    Variant,
)


def test_registry_keys_match_names_and_include_the_default_models():
    assert all(key == variant.name for key, variant in VARIANTS.items())
    assert set(DEFAULT_MODELS) <= set(VARIANTS)
    assert list(MODEL_KINDS) == list(VARIANTS)


def test_every_variant_uses_only_declared_features():
    for variant in VARIANTS.values():
        assert_no_leakage(variant.features())
        assert len(variant.features()) == len(set(variant.features()))


def test_the_reference_variants_use_every_feature():
    assert VARIANTS["baseline"].features() == FEATURE_COLUMNS
    assert VARIANTS["lightgbm"].features() == FEATURE_COLUMNS


def test_dropping_groups_removes_exactly_those_features():
    no_calendar = set(VARIANTS["baseline_no_calendar"].features())
    assert not no_calendar & set(CALENDAR_FEATURES)
    assert no_calendar == set(FEATURE_COLUMNS) - set(CALENDAR_FEATURES)
    no_history = set(VARIANTS["baseline_no_history"].features())
    assert not no_history & set(SELLER_HISTORY_FEATURES)
    assert not no_history & set(CALENDAR_FEATURES)


def test_the_benchmark_variant_uses_only_the_promised_days():
    assert VARIANTS["promised_days_only"].features() == ("promised_days",)
    assert VARIANTS["promised_days_only"].categorical_features == ()


def test_numeric_and_categorical_features_partition_the_feature_list():
    for variant in VARIANTS.values():
        combined = set(variant.numeric_features) | set(variant.categorical_features)
        assert combined == set(variant.features())
        assert set(variant.numeric_features) <= set(NUMERIC_FEATURES)
        assert set(variant.categorical_features) <= set(CATEGORICAL_FEATURES)


def test_training_window_and_weighting_variants_are_described_in_data():
    assert VARIANTS["lightgbm_decay"].halflife_days == 120.0
    assert VARIANTS["lightgbm_recent"].train_since == "2017-07-01"
    assert VARIANTS["lightgbm_regularized"].lgbm_overrides["num_leaves"] == 7


def test_invalid_variants_are_rejected():
    with pytest.raises(ValueError, match="algorithm"):
        Variant("x", "magic")
    with pytest.raises(ValueError, match="unknown feature"):
        Variant("x", "logreg", drop=("not_a_feature",))
    with pytest.raises(ValueError, match="at least one feature"):
        Variant("x", "logreg", keep_only=("promised_days",), drop=("promised_days",))
    with pytest.raises(ValueError, match="halflife"):
        Variant("x", "logreg", halflife_days=0)
