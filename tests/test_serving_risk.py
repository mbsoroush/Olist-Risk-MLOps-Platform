import pytest

from olist_risk.serving.risk import ACTIONS, LEVELS, RiskBands, parse_risk_bands, risk_level


def test_bands_must_be_ordered_and_between_zero_and_one():
    RiskBands(0.1, 0.2)
    RiskBands(0.3, 0.3)
    for medium, high in ((0.3, 0.2), (-0.1, 0.2), (0.1, 1.1)):
        with pytest.raises(ValueError, match="invalid risk bands"):
            RiskBands(medium, high)


def test_risk_levels_switch_exactly_at_the_cut_offs():
    bands = RiskBands(medium=0.10, high=0.20)
    assert risk_level(0.0999, bands) == "low"
    assert risk_level(0.10, bands) == "medium"
    assert risk_level(0.1999, bands) == "medium"
    assert risk_level(0.20, bands) == "high"
    assert risk_level(1.0, bands) == "high"


def test_every_level_has_a_suggested_action():
    assert set(ACTIONS) == set(LEVELS)
    assert all(text.strip() for text in ACTIONS.values())


def test_bands_are_read_from_the_training_artifact():
    bands = parse_risk_bands({"threshold": 0.1, "risk_bands": {"medium": 0.1, "high": 0.25}})
    assert (bands.medium, bands.high, bands.derived) == (0.1, 0.25, False)


def test_older_artifacts_fall_back_to_the_threshold():
    bands = parse_risk_bands({"threshold": 0.12})
    assert bands.medium == pytest.approx(0.12)
    assert bands.high == pytest.approx(0.24)
    assert bands.derived is True
    assert parse_risk_bands({"threshold": 0.8}).high == 1.0


def test_an_artifact_without_any_threshold_is_rejected():
    with pytest.raises(ValueError, match="neither"):
        parse_risk_bands({"policy": "max F2"})
