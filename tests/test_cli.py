import pytest

from olist_risk import __version__
from olist_risk.cli import main


def test_version_command_prints_the_version(capsys):
    assert main(["version"]) == 0
    assert __version__ in capsys.readouterr().out


def test_doctor_reports_configuration_without_leaking_the_password(capsys, tmp_path):
    environ = {"POSTGRES_PASSWORD": "s3cret-value", "OLIST_DATA_DIR": str(tmp_path)}
    assert main(["doctor"], environ=environ, dotenv_path=None) == 0
    out = capsys.readouterr().out
    assert "s3cret-value" not in out
    assert "postgresql://olist:***@localhost:5432/olist" in out
    assert "password       set" in out
    assert "exists" in out


def test_doctor_warns_when_password_and_data_dir_are_missing(capsys, tmp_path):
    environ = {"OLIST_DATA_DIR": str(tmp_path / "missing")}
    assert main(["doctor"], environ=environ, dotenv_path=None) == 0
    out = capsys.readouterr().out
    assert "NOT SET" in out
    assert "missing" in out


def test_doctor_fails_on_invalid_configuration(capsys):
    assert main(["doctor"], environ={"POSTGRES_PORT": "abc"}, dotenv_path=None) == 1
    assert "configuration error" in capsys.readouterr().err


def test_unknown_command_exits_with_usage_error():
    with pytest.raises(SystemExit) as exc:
        main(["nope"])
    assert exc.value.code == 2


def test_command_is_required():
    with pytest.raises(SystemExit) as exc:
        main([])
    assert exc.value.code == 2
