"""Static checks of the Airflow stack: compose services, image, secrets and Makefile targets."""

import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
AIRFLOW_SERVICES = (
    "airflow-init",
    "airflow-apiserver",
    "airflow-scheduler",
    "airflow-dag-processor",
)
SECRET_VARIABLES = ("AIRFLOW__CORE__FERNET_KEY", "AIRFLOW__API_AUTH__JWT_SECRET")


def _services():
    return yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))["services"]


def _makefile() -> str:
    return (ROOT / "Makefile").read_text(encoding="utf-8")


def test_every_airflow_service_is_behind_the_airflow_profile():
    services = _services()
    for name in AIRFLOW_SERVICES:
        assert services[name]["profiles"] == ["airflow"], name


def test_the_other_services_do_not_depend_on_airflow():
    for name, service in _services().items():
        if name not in AIRFLOW_SERVICES:
            assert "airflow" not in str(service.get("depends_on", "")), name


def test_secrets_come_from_the_environment_and_are_never_written_into_compose():
    env = _services()["airflow-apiserver"]["environment"]
    for variable in SECRET_VARIABLES:
        assert re.fullmatch(r"\$\{AIRFLOW_[A-Z_]+:-\}", env[variable]), variable


def test_compose_does_not_demand_airflow_secrets_for_unrelated_commands():
    assert ":?" not in "".join(
        value
        for value in _services()["airflow-apiserver"]["environment"].values()
        if "AIRFLOW_" in str(value) and "POSTGRES" not in str(value)
    )


def test_the_ui_is_only_published_on_this_machine():
    ports = _services()["airflow-apiserver"]["ports"]
    assert all(port.startswith("127.0.0.1:") for port in ports)


def test_airflow_reaches_postgres_by_service_name_and_the_host_for_mlflow_and_the_api():
    env = _services()["airflow-scheduler"]["environment"]
    assert env["POSTGRES_HOST"] == "postgres"
    assert "host.docker.internal" in env["MLFLOW_TRACKING_URI"]
    assert "host.docker.internal" in env["OLIST_API_URL"]
    assert "host.docker.internal:host-gateway" in _services()["airflow-scheduler"]["extra_hosts"]


def test_every_folder_compose_mounts_into_airflow_exists():
    for volume in _services()["airflow-scheduler"]["volumes"]:
        source = volume.split(":", 1)[0]
        if source.startswith("./") and source != "./data":  # data/ is untracked except .gitkeep
            assert (ROOT / source).exists(), source


def test_the_image_keeps_the_project_in_its_own_environment():
    text = (ROOT / "docker" / "airflow" / "Dockerfile").read_text(encoding="utf-8")
    assert "python -m venv /opt/olist-venv" in text
    assert '".[train]"' in text


def test_env_example_has_only_placeholder_airflow_secrets():
    values = dict(
        line.split("=", 1)
        for line in (ROOT / ".env.example").read_text(encoding="utf-8").splitlines()
        if "=" in line
    )
    assert values["AIRFLOW_FERNET_KEY"] == "change-me"
    assert values["AIRFLOW_JWT_SECRET"] == "change-me"


def test_make_targets_exist_and_start_is_guarded_by_the_secrets_check():
    makefile = _makefile()
    phony = " ".join(re.findall(r"\.PHONY:(.*?)\n\n", makefile, re.S)).replace("\\\n", " ")
    for target in (
        "airflow-secrets",
        "airflow-check",
        "airflow-up",
        "airflow-down",
        "airflow-logs",
    ):
        assert re.search(rf"^{target}:", makefile, re.M), target
        assert target in phony, target
    assert re.search(r"^airflow-up: airflow-check", makefile, re.M)


def test_the_scheduler_health_endpoint_is_switched_on_because_its_healthcheck_uses_it():
    scheduler = _services()["airflow-scheduler"]
    assert "8974" in str(scheduler["healthcheck"]["test"])
    assert scheduler["environment"]["AIRFLOW__SCHEDULER__ENABLE_HEALTH_CHECK"] == "true"
