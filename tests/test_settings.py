import pytest

from olist_risk.settings import (
    DatabaseSettings,
    Settings,
    SettingsError,
    load_dotenv,
    parse_dotenv,
)


def test_defaults_when_environment_is_empty():
    settings = Settings.from_env({})
    assert settings.database.host == "localhost"
    assert settings.database.port == 5432
    assert settings.database.name == "olist"
    assert settings.database.test_name == "olist_test"
    assert settings.database.password is None
    assert settings.log_level == "INFO"
    assert str(settings.data_dir) == "data"


def test_environment_overrides_defaults():
    settings = Settings.from_env(
        {
            "POSTGRES_HOST": "postgres",
            "POSTGRES_PORT": "6543",
            "POSTGRES_DB": "warehouse",
            "POSTGRES_USER": "me",
            "POSTGRES_PASSWORD": "pw",
            "POSTGRES_TEST_DB": "warehouse_test",
            "OLIST_DATA_DIR": "/tmp/olist",
            "OLIST_LOG_LEVEL": "debug",
        }
    )
    assert settings.database.host == "postgres"
    assert settings.database.port == 6543
    assert settings.database.name == "warehouse"
    assert settings.database.user == "me"
    assert settings.database.password == "pw"
    assert settings.log_level == "DEBUG"
    assert str(settings.data_dir) == "/tmp/olist"


def test_invalid_port_is_rejected():
    with pytest.raises(SettingsError, match="POSTGRES_PORT"):
        Settings.from_env({"POSTGRES_PORT": "not-a-number"})
    with pytest.raises(SettingsError, match="out of range"):
        Settings.from_env({"POSTGRES_PORT": "70000"})


def test_invalid_log_level_is_rejected():
    with pytest.raises(SettingsError, match="OLIST_LOG_LEVEL"):
        Settings.from_env({"OLIST_LOG_LEVEL": "LOUD"})


def test_empty_password_counts_as_unset():
    assert Settings.from_env({"POSTGRES_PASSWORD": ""}).database.password is None


def test_password_never_appears_in_repr_or_masked_url():
    db = DatabaseSettings(password="s3cret-value")
    assert "s3cret-value" not in repr(db)
    assert "s3cret-value" not in db.masked_url()
    assert "***" in db.masked_url()


def test_connection_url_requires_password_and_escapes_it():
    with pytest.raises(SettingsError, match="POSTGRES_PASSWORD"):
        DatabaseSettings().connection_url()
    url = DatabaseSettings(password="p@ss/word").connection_url()
    assert url == "postgresql://olist:p%40ss%2Fword@localhost:5432/olist"


def test_for_tests_points_at_the_separate_database():
    db = DatabaseSettings(name="olist", test_name="olist_test").for_tests()
    assert db.name == "olist_test"


def test_for_tests_refuses_the_real_database():
    with pytest.raises(SettingsError, match="never touch the real database"):
        DatabaseSettings(name="olist", test_name="olist").for_tests()


def test_parse_dotenv_handles_comments_quotes_and_export():
    text = "\n".join(
        [
            "# a comment",
            "",
            "A=1",
            'B="two words"',
            "C='single'",
            "export D=4",
            "not a pair",
            "E=with=equals",
        ]
    )
    assert parse_dotenv(text) == {
        "A": "1",
        "B": "two words",
        "C": "single",
        "D": "4",
        "E": "with=equals",
    }


def test_load_dotenv_never_overrides_existing_variables(tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text("A=from_file\nB=from_file\n", encoding="utf-8")
    environ = {"A": "from_real_env"}
    loaded = load_dotenv(env_file, environ)
    assert environ == {"A": "from_real_env", "B": "from_file"}
    assert loaded == ["B"]


def test_load_dotenv_missing_file_is_a_noop(tmp_path):
    environ = {}
    assert load_dotenv(tmp_path / "nope.env", environ) == []
    assert environ == {}


def test_mlflow_settings_have_defaults_and_can_be_overridden():
    default = Settings.from_env({})
    assert default.mlflow_tracking_uri == "http://localhost:5001"
    assert default.mlflow_db_name == "mlflow"
    custom = Settings.from_env(
        {"MLFLOW_TRACKING_URI": "http://mlflow:5000", "MLFLOW_DB_NAME": "tracking"}
    )
    assert custom.mlflow_tracking_uri == "http://mlflow:5000"
    assert custom.mlflow_db_name == "tracking"


def test_airflow_database_name_has_a_default_and_can_be_overridden():
    assert Settings.from_env({}).airflow_db_name == "airflow"
    assert (
        Settings.from_env({"AIRFLOW_DB_NAME": "orchestration"}).airflow_db_name == "orchestration"
    )


def test_connection_url_can_target_another_database_and_driver():
    db = DatabaseSettings(password="p@ss", port=5433)
    assert db.connection_url("mlflow") == "postgresql://olist:p%40ss@localhost:5433/mlflow"
    url = db.connection_url("mlflow", driver="postgresql+psycopg")
    assert url == "postgresql+psycopg://olist:p%40ss@localhost:5433/mlflow"
    assert db.connection_url() == "postgresql://olist:p%40ss@localhost:5433/olist"


def test_the_served_model_alias_defaults_to_champion_and_can_be_changed():
    assert Settings.from_env({}).model_alias == "champion"
    assert Settings.from_env({"OLIST_MODEL_ALIAS": "candidate"}).model_alias == "candidate"
