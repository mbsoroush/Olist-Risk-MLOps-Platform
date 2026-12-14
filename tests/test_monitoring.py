"""The monitoring stack as code: dashboard, Prometheus config and alerts, Grafana provisioning
and the Compose services are checked against each other and against the API's real metrics."""

import json
import os
import re
from pathlib import Path

import yaml

from olist_risk.cli import main
from olist_risk.monitoring.dashboard import (
    DASHBOARD_PATH,
    DASHBOARD_UID,
    build_dashboard,
    dashboard_json,
)
from olist_risk.serving.metric_names import exposed_series

ROOT = Path(__file__).resolve().parents[1]
METRIC_TOKEN = re.compile(r"\bolist_[a-z_]+\b")
DIGEST_PIN = re.compile(r"@sha256:[0-9a-f]{64}")


def _load(path):
    return yaml.safe_load((ROOT / path).read_text(encoding="utf-8"))


def _exprs(dashboard):
    return [t["expr"] for panel in dashboard["panels"] for t in panel["targets"]]


def _balanced(text):
    for open_char, close_char in (("(", ")"), ("{", "}"), ("[", "]")):
        if text.count(open_char) != text.count(close_char):
            return False
    return text.count('"') % 2 == 0


def test_the_dashboard_has_unique_panels_with_queries():
    dashboard = build_dashboard()
    panels = dashboard["panels"]
    assert dashboard["uid"] == DASHBOARD_UID
    assert [p["id"] for p in panels] == list(range(1, len(panels) + 1))
    assert len({p["title"] for p in panels}) == len(panels)
    for panel in panels:
        assert panel["targets"], panel["title"]
        assert panel["datasource"]["uid"] == "prometheus"
        for target in panel["targets"]:
            assert target["expr"].strip()
            assert target["datasource"]["uid"] == "prometheus"


def test_the_dashboard_covers_what_the_assignment_asks_for():
    titles = " | ".join(p["title"].lower() for p in build_dashboard()["panels"])
    for needed in ("requests", "error", "latency", "risk level", "orders scored"):
        assert needed in titles, needed
    assert "drift" in titles


def test_panels_fit_the_24_column_grid_without_overlapping():
    taken = {}
    for panel in build_dashboard()["panels"]:
        grid = panel["gridPos"]
        assert grid["x"] >= 0 and grid["x"] + grid["w"] <= 24, panel["title"]
        for x in range(grid["x"], grid["x"] + grid["w"]):
            for y in range(grid["y"], grid["y"] + grid["h"]):
                assert (x, y) not in taken, f"{panel['title']} overlaps {taken[(x, y)]}"
                taken[(x, y)] = panel["title"]


def test_every_series_the_dashboard_queries_is_exposed_by_the_api():
    exposed = exposed_series()
    for expr in _exprs(build_dashboard()):
        for token in METRIC_TOKEN.findall(expr):
            assert token in exposed, f"{token} in {expr}"
        assert _balanced(expr), expr


def test_the_committed_dashboard_file_is_what_the_builder_produces():
    committed = (ROOT / DASHBOARD_PATH).read_text(encoding="utf-8")
    assert committed == dashboard_json()
    assert json.loads(committed)["uid"] == DASHBOARD_UID


def test_the_dashboard_command_can_check_the_committed_file():
    previous = Path.cwd()
    os.chdir(ROOT)
    try:
        assert main(["build-dashboard", "--check"]) == 0
    finally:
        os.chdir(previous)


def test_prometheus_scrapes_the_api_metrics_endpoint():
    config = _load("monitoring/prometheus/prometheus.yml")
    jobs = {job["job_name"]: job for job in config["scrape_configs"]}
    api = jobs["olist-api"]
    assert api["metrics_path"] == "/metrics"
    assert api["static_configs"][0]["targets"] == ["host.docker.internal:8000"]
    assert config["rule_files"] == ["/etc/prometheus/alerts.yml"]


def test_alert_rules_are_complete_and_use_real_series():
    groups = _load("monitoring/prometheus/alerts.yml")["groups"]
    rules = [rule for group in groups for rule in group["rules"]]
    names = [rule["alert"] for rule in rules]
    assert len(names) == len(set(names))
    for expected in ("ApiDown", "HighErrorRate", "SlowPredictions", "RiskDistributionDrift"):
        assert expected in names
    exposed = exposed_series()
    for rule in rules:
        assert rule["for"] and rule["labels"]["severity"] and rule["annotations"]["summary"]
        assert _balanced(rule["expr"]), rule["alert"]
        for token in METRIC_TOKEN.findall(rule["expr"]):
            assert token in exposed, f"{rule['alert']}: {token}"


def test_alerts_refer_to_the_job_prometheus_actually_scrapes():
    config = _load("monitoring/prometheus/prometheus.yml")
    jobs = {job["job_name"] for job in config["scrape_configs"]}
    for group in _load("monitoring/prometheus/alerts.yml")["groups"]:
        for rule in group["rules"]:
            for job in re.findall(r'job="([^"]+)"', rule["expr"]):
                assert job in jobs


def test_grafana_is_provisioned_with_the_datasource_the_dashboard_uses():
    sources = _load("monitoring/grafana/provisioning/datasources/prometheus.yml")["datasources"]
    assert sources[0]["uid"] == build_dashboard()["panels"][0]["datasource"]["uid"]
    assert sources[0]["url"] == "http://prometheus:9090"
    providers = _load("monitoring/grafana/provisioning/dashboards/dashboards.yml")["providers"]
    assert providers[0]["options"]["path"] == "/var/lib/grafana/dashboards"


def test_compose_runs_prometheus_and_grafana_pinned_by_digest_under_a_profile():
    services = _load("docker-compose.yml")["services"]
    for name in ("prometheus", "grafana"):
        service = services[name]
        assert service["profiles"] == ["monitoring"]
        assert DIGEST_PIN.search(service["image"]), f"{name} is not pinned by digest"
    assert services["grafana"]["depends_on"] == ["prometheus"]
    assert "host.docker.internal:host-gateway" in services["prometheus"]["extra_hosts"]


def test_every_file_compose_mounts_into_the_monitoring_containers_exists():
    services = _load("docker-compose.yml")["services"]
    for name in ("prometheus", "grafana"):
        for volume in services[name]["volumes"]:
            source = volume.split(":", 1)[0]
            if source.startswith("./"):
                assert (ROOT / source).exists(), f"{name}: {source}"


def test_grafana_opens_the_dashboard_and_does_not_allow_sign_up():
    env = _load("docker-compose.yml")["services"]["grafana"]["environment"]
    assert env["GF_DASHBOARDS_DEFAULT_HOME_DASHBOARD_PATH"].endswith("olist-api.json")
    assert env["GF_USERS_ALLOW_SIGN_UP"] == "false"
