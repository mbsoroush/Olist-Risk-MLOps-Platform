import pytest

from olist_risk.serving import metric_names as names


def test_the_metrics_the_api_registers_are_exactly_the_documented_ones():
    pytest.importorskip("prometheus_client")
    from olist_risk.serving.metrics import ServiceMetrics

    families = {family.name for family in ServiceMetrics().registry.collect()}
    expected = {name.removesuffix("_total") for name in names.COUNTERS}
    expected |= set(names.HISTOGRAMS) | set(names.GAUGES)
    assert families == expected


def test_the_series_a_dashboard_may_use_include_histogram_parts():
    series = names.exposed_series()
    assert names.SCORE + "_bucket" in series
    assert names.MISSING + "_sum" in series
    assert names.HTTP_LATENCY + "_count" in series
    assert names.RISK in series
    assert "olist_not_a_metric" not in series
