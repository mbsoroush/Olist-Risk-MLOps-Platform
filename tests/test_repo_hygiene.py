"""Guards that keep secrets and bad habits out of the repository."""

import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# A literal "scheme://user:password@host" URL with a real-looking password.
URL_WITH_PASSWORD = re.compile(r"://[A-Za-z0-9_.-]+:[^@\s{}$*]+@")
ALLOWED_PLACEHOLDERS = {"", "change-me"}


def test_dotenv_is_gitignored():
    lines = (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert ".env" in [line.strip() for line in lines]


def test_env_example_contains_only_placeholder_passwords():
    for line in (ROOT / ".env.example").read_text(encoding="utf-8").splitlines():
        if line.startswith("POSTGRES_PASSWORD="):
            assert line.split("=", 1)[1] in ALLOWED_PLACEHOLDERS


def test_source_has_no_hardcoded_credentials_in_urls():
    for path in (ROOT / "src").rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        assert not URL_WITH_PASSWORD.search(text), f"credentials in URL: {path}"


def test_url_pattern_actually_detects_a_leak():
    assert URL_WITH_PASSWORD.search("postgresql://olist:hunter2@db:5432/olist")
    assert not URL_WITH_PASSWORD.search("postgresql://{user}:***@{host}")


def test_integration_tests_never_default_to_the_real_database():
    text = (ROOT / ".env.example").read_text(encoding="utf-8")
    values = dict(line.split("=", 1) for line in text.splitlines() if "=" in line)
    assert values["POSTGRES_TEST_DB"] != values["POSTGRES_DB"]


def test_make_install_installs_every_optional_extra():
    """A missing extra silently skips the tests that need it, so it must never go unnoticed."""
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    extras = set(pyproject["project"]["optional-dependencies"])
    makefile = (ROOT / "Makefile").read_text(encoding="utf-8")
    install = next(line for line in makefile.splitlines() if "pip install -e" in line)
    installed = set(re.search(r"\[(.*?)\]", install).group(1).split(","))
    assert installed == extras
