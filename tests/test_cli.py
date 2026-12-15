import pytest

from olist_risk import __version__
from olist_risk.cli import build_parser, main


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


def test_all_pipeline_commands_are_registered():
    parser = build_parser()
    for command in (
        "db-init",
        "build-processed",
        "build-features",
        "validate",
        "run",
        "ingest",
        "mlflow-serve",
    ):
        assert parser.parse_args([command]).command == command


def test_ingest_accepts_repeated_table_options():
    args = build_parser().parse_args(["ingest", "--table", "orders", "--table", "customers"])
    assert args.tables == ["orders", "customers"]


def test_ingest_without_tables_means_all():
    assert build_parser().parse_args(["ingest"]).tables is None


def test_ingest_rejects_unknown_tables():
    with pytest.raises(SystemExit) as exc:
        build_parser().parse_args(["ingest", "--table", "nope"])
    assert exc.value.code == 2


def test_database_commands_need_a_password(capsys):
    assert main(["validate"], environ={}, dotenv_path=None) == 1
    assert "POSTGRES_PASSWORD" in capsys.readouterr().err


def test_doctor_shows_the_mlflow_address(capsys, tmp_path):
    environ = {"OLIST_DATA_DIR": str(tmp_path), "MLFLOW_TRACKING_URI": "http://mlflow:5000"}
    assert main(["doctor"], environ=environ, dotenv_path=None) == 0
    assert "http://mlflow:5000" in capsys.readouterr().out


def test_train_options_are_parsed():
    parser = build_parser()
    args = parser.parse_args(["train"])
    assert (args.models, args.no_register, args.tracking_uri) == (None, False, None)
    args = parser.parse_args(
        ["train", "--model", "baseline", "--no-register", "--tracking-uri", "http://x:1"]
    )
    assert args.models == ["baseline"]
    assert args.no_register is True
    assert args.tracking_uri == "http://x:1"


def test_train_rejects_unknown_models():
    with pytest.raises(SystemExit) as exc:
        build_parser().parse_args(["train", "--model", "magic"])
    assert exc.value.code == 2


def test_mlflow_db_init_is_registered_and_needs_a_password(capsys):
    assert build_parser().parse_args(["mlflow-db-init"]).command == "mlflow-db-init"
    assert main(["mlflow-db-init"], environ={}, dotenv_path=None) == 1
    assert "POSTGRES_PASSWORD" in capsys.readouterr().err


def test_airflow_db_init_is_registered_and_needs_a_password(capsys):
    assert build_parser().parse_args(["airflow-db-init"]).command == "airflow-db-init"
    assert main(["airflow-db-init"], environ={}, dotenv_path=None) == 1
    assert "POSTGRES_PASSWORD" in capsys.readouterr().err


def test_variants_command_lists_every_variant_without_needing_a_database(capsys):
    from olist_risk.training.variants import VARIANTS

    assert main(["variants"]) == 0
    out = capsys.readouterr().out
    for name in VARIANTS:
        assert name in out


def test_experiment_options_are_parsed():
    parser = build_parser()
    args = parser.parse_args(["experiment"])
    assert (args.variants, args.tracking_uri) == (None, None)
    args = parser.parse_args(["experiment", "--variant", "baseline", "--variant", "lightgbm"])
    assert args.variants == ["baseline", "lightgbm"]


def test_experiment_rejects_unknown_variants():
    with pytest.raises(SystemExit) as exc:
        build_parser().parse_args(["experiment", "--variant", "magic"])
    assert exc.value.code == 2


def test_train_accepts_any_variant_name():
    args = build_parser().parse_args(["train", "--model", "lightgbm_regularized"])
    assert args.models == ["lightgbm_regularized"]


def test_serve_and_smoke_test_options_are_parsed():
    parser = build_parser()
    serve = parser.parse_args(["serve"])
    assert (serve.host, serve.port) == ("127.0.0.1", 8000)
    custom = parser.parse_args(["serve", "--host", "0.0.0.0", "--port", "9000"])
    assert (custom.host, custom.port) == ("0.0.0.0", 9000)
    smoke = parser.parse_args(["smoke-test", "--url", "http://api:8000"])
    assert smoke.url == "http://api:8000"
    assert parser.parse_args(["smoke-test"]).url == "http://127.0.0.1:8000"


def test_smoke_test_needs_a_database_password(capsys):
    assert main(["smoke-test"], environ={}, dotenv_path=None) == 1
    assert "POSTGRES_PASSWORD" in capsys.readouterr().err
