"""GitHub Actions and GitLab CI must run the same checks through the same make targets."""

import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
SHARED_DOCKER_COMMANDS = {
    "docker compose config --quiet",
    "docker build -t olist-risk:ci .",
    "docker run --rm olist-risk:ci version",
}


def _load(path: str) -> dict:
    return yaml.safe_load((ROOT / path).read_text(encoding="utf-8"))


def _github_commands() -> list[str]:
    lines: list[str] = []
    for job in _load(".github/workflows/ci.yml")["jobs"].values():
        for step in job["steps"]:
            lines += [line.strip() for line in step.get("run", "").splitlines()]
    return lines


def _gitlab_commands() -> list[str]:
    lines: list[str] = []
    for job in _load(".gitlab-ci.yml").values():
        if isinstance(job, dict) and ("script" in job or "before_script" in job):
            for field in ("before_script", "script"):
                for command in job.get(field, []):
                    lines += [line.strip() for line in str(command).splitlines()]
    return lines


def _make_targets(lines: list[str]) -> set[str]:
    return {m.group(1) for line in lines if (m := re.match(r"make ([a-z-]+)$", line))}


def test_both_pipelines_call_the_same_make_targets():
    assert _make_targets(_github_commands()) == _make_targets(_gitlab_commands())
    assert _make_targets(_gitlab_commands()) == {"install", "check", "test-db"}


def test_both_pipelines_run_the_same_docker_checks():
    assert set(_github_commands()) >= SHARED_DOCKER_COMMANDS
    assert set(_gitlab_commands()) >= SHARED_DOCKER_COMMANDS


def test_both_pipelines_use_the_same_python_and_database_versions():
    github = _load(".github/workflows/ci.yml")["jobs"]
    gitlab = _load(".gitlab-ci.yml")
    github_python = next(
        step["with"]["python-version"]
        for step in github["test"]["steps"]
        if "python-version" in step.get("with", {})
    )
    assert gitlab[".python-job"]["image"] == f"python:{github_python}"
    assert github["integration"]["services"]["postgres"]["image"] == "postgres:16"
    assert gitlab["integration"]["services"][0]["name"] == "postgres:16"


def test_the_integration_job_uses_the_same_database_settings_in_both():
    github = _load(".github/workflows/ci.yml")["jobs"]["integration"]["env"]
    gitlab = _load(".gitlab-ci.yml")["integration"]["variables"]
    for name in ("POSTGRES_DB", "POSTGRES_USER", "POSTGRES_PASSWORD", "POSTGRES_TEST_DB"):
        assert github[name] == gitlab[name], name


def test_gitlab_reaches_the_database_service_by_its_alias():
    job = _load(".gitlab-ci.yml")["integration"]
    assert job["services"][0]["alias"] == "postgres"
    assert job["variables"]["POSTGRES_HOST"] == "postgres"


def test_every_job_is_in_a_declared_stage():
    config = _load(".gitlab-ci.yml")
    for name, job in config.items():
        if isinstance(job, dict) and "stage" in job:
            assert job["stage"] in config["stages"], name
