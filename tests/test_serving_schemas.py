import pytest

from olist_risk.features import CATEGORICAL_FEATURES, FEATURE_COLUMNS, NUMERIC_FEATURES


def _schemas():
    pytest.importorskip("pydantic")
    from olist_risk.serving import schemas

    return schemas


def test_the_input_fields_are_the_feature_contract():
    schemas = _schemas()
    assert set(schemas.OrderFeatures.model_fields) == set(FEATURE_COLUMNS)
    assert set(schemas.EXAMPLE_ORDER["features"]) == set(FEATURE_COLUMNS)


def test_every_feature_is_optional():
    schemas = _schemas()
    assert schemas.OrderFeatures().model_dump() == dict.fromkeys(FEATURE_COLUMNS)


def test_numbers_and_categories_have_their_types_checked():
    schemas = _schemas()
    from pydantic import ValidationError

    schemas.OrderFeatures(**{name: 1 for name in NUMERIC_FEATURES})
    schemas.OrderFeatures(**{name: "x" for name in CATEGORICAL_FEATURES})
    with pytest.raises(ValidationError):
        schemas.OrderFeatures(promised_days="soon")
    with pytest.raises(ValidationError):
        schemas.OrderFeatures(category=["not", "text"])


def test_unknown_fields_are_rejected_everywhere():
    schemas = _schemas()
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        schemas.OrderFeatures(surprise=1)
    with pytest.raises(ValidationError):
        schemas.PredictRequest(order_id="a", features={}, extra="x")


def test_the_documented_example_is_a_valid_request():
    schemas = _schemas()
    request = schemas.PredictRequest(**schemas.EXAMPLE_ORDER)
    assert request.order_id == "demo-0001"
    assert request.features.promised_days == 21


def test_order_ids_must_be_present_and_reasonable():
    schemas = _schemas()
    from pydantic import ValidationError

    for bad in ("", "x" * 65):
        with pytest.raises(ValidationError):
            schemas.PredictRequest(order_id=bad, features={})


def test_batches_have_size_limits():
    schemas = _schemas()
    from pydantic import ValidationError

    one = {"order_id": "a", "features": {}}
    schemas.BatchRequest(orders=[one])
    with pytest.raises(ValidationError):
        schemas.BatchRequest(orders=[])
    with pytest.raises(ValidationError):
        schemas.BatchRequest(orders=[one] * 1001)
