"""Command-line interface: ``olist-risk <command>``.

Commands are added part by part (ingest, features, train, serve, ...).
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from collections.abc import MutableMapping, Sequence
from pathlib import Path

from olist_risk import __version__
from olist_risk.constants import MIN_PYTHON, PROCESSED_SCHEMA, RAW_SCHEMA
from olist_risk.db import DatabaseError, PsycopgRunner, connect, ensure_database
from olist_risk.ingest.loader import IngestError, load_raw
from olist_risk.ingest.specs import RAW_TABLES
from olist_risk.logging_setup import configure_logging
from olist_risk.mlflow_server import build_server_command
from olist_risk.monitoring.dashboard import DASHBOARD_PATH, dashboard_json
from olist_risk.pipeline import (
    SplitSummary,
    build_features,
    build_processed,
    feature_summary,
    init_database,
    processed_row_counts,
    validate,
)
from olist_risk.serving.smoke import SmokeError, fetch_sample_payload, run_smoke_test
from olist_risk.serving.traffic import fetch_orders, run_traffic
from olist_risk.settings import Settings, SettingsError, load_dotenv
from olist_risk.training.config import MODEL_KINDS, TrainConfig, TrainingError
from olist_risk.training.variants import VARIANTS
from olist_risk.validation import CheckResult, format_report, has_errors


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="olist-risk", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("version", help="Print the package version.")

    doctor = sub.add_parser(
        "doctor", help="Check the environment and print the effective configuration."
    )
    doctor.add_argument("--db", action="store_true", help="Also test the database connection.")

    sub.add_parser("db-init", help="Create the schemas and the load log table.")

    ingest = sub.add_parser("ingest", help="Load the Olist CSV files into the raw schema.")
    ingest.add_argument(
        "--table",
        action="append",
        dest="tables",
        choices=[spec.name for spec in RAW_TABLES],
        help="Load only this table (repeatable). Default: all tables.",
    )

    sub.add_parser("build-processed", help="Rebuild the processed schema from raw.")
    sub.add_parser("mlflow-db-init", help="Create the PostgreSQL database MLflow stores runs in.")
    sub.add_parser(
        "airflow-db-init", help="Create the PostgreSQL database Airflow keeps its state in."
    )
    sub.add_parser(
        "mlflow-serve",
        help="Run the MLflow server from this virtual environment (no Docker needed).",
    )
    train = sub.add_parser(
        "train", help="Train models, track them in MLflow, register the champion."
    )
    train.add_argument(
        "--model",
        action="append",
        dest="models",
        choices=list(MODEL_KINDS),
        help="Train only this model (repeatable). Default: all models.",
    )
    train.add_argument(
        "--no-register", action="store_true", help="Do not register the champion in MLflow."
    )
    train.add_argument("--tracking-uri", help="MLflow tracking URI (default from the environment).")

    sub.add_parser("variants", help="List the model variants that can be trained or compared.")
    dashboard = sub.add_parser("build-dashboard", help="Write the Grafana dashboard JSON.")
    dashboard.add_argument(
        "--check", action="store_true", help="Only check that the committed file is up to date."
    )
    traffic = sub.add_parser(
        "traffic", help="Send real orders to the API so the dashboards show live data."
    )
    traffic.add_argument("--url", default="http://127.0.0.1:8000", help="Base URL of the API.")
    traffic.add_argument("--count", type=int, default=200, help="Number of orders to send.")
    traffic.add_argument("--rate", type=float, default=5.0, help="Requests per second.")
    traffic.add_argument(
        "--drift", type=float, default=0.0, help="Share of orders shifted to look harder (0 to 1)."
    )
    traffic.add_argument("--seed", type=int, default=0, help="Random seed.")
    serve = sub.add_parser("serve", help="Run the prediction API (serves the champion model).")
    serve.add_argument("--host", default="127.0.0.1", help="Address to listen on.")
    serve.add_argument("--port", type=int, default=8000, help="Port to listen on.")
    smoke = sub.add_parser("smoke-test", help="Call a running API with a real order and check it.")
    smoke.add_argument("--url", default="http://127.0.0.1:8000", help="Base URL of the API.")
    experiment = sub.add_parser(
        "experiment", help="Compare model variants on validation and a rolling backtest."
    )
    experiment.add_argument(
        "--variant",
        action="append",
        dest="variants",
        choices=list(MODEL_KINDS),
        help="Compare only this variant (repeatable). Default: all variants.",
    )
    experiment.add_argument(
        "--tracking-uri", help="MLflow tracking URI (default from the environment)."
    )
    sub.add_parser("build-features", help="Rebuild the feature table from processed.")
    sub.add_parser("validate", help="Run the data quality checks (exit 1 on errors).")
    sub.add_parser(
        "run", help="db-init, ingest, build-processed, validate and build-features in one go."
    )
    return parser


def cmd_variants() -> int:
    print(f"{'variant':<22} {'algorithm':<9} {'features':>8}  description")
    for variant in VARIANTS.values():
        print(
            f"{variant.name:<22} {variant.algorithm:<9} {len(variant.features()):>8}  "
            f"{variant.description}"
        )
    return 0


def cmd_version() -> int:
    print(f"olist-risk {__version__}")
    return 0


def _check_database(settings: Settings) -> bool:
    try:
        with connect(settings.database) as conn:
            PsycopgRunner(conn).fetch_row("SELECT 1")
    except (SettingsError, DatabaseError, ImportError) as exc:
        print(f"  connection     FAIL: {exc}")
        return False
    print("  connection     ok")
    return True


def cmd_doctor(settings: Settings, check_db: bool = False) -> int:
    py_ok = sys.version_info >= MIN_PYTHON
    py_version = ".".join(str(part) for part in sys.version_info[:3])
    needed = ".".join(str(part) for part in MIN_PYTHON)
    data_dir = settings.data_dir.resolve()

    print("olist-risk doctor")
    print(f"  python         {py_version}  {'ok' if py_ok else f'FAIL (need >= {needed})'}")
    print(f"  database       {settings.database.masked_url()}")
    print(f"  test database  {settings.database.test_name}")
    print(f"  password       {'set' if settings.database.password else 'NOT SET (warning)'}")
    print(f"  data dir       {data_dir}  {'exists' if data_dir.is_dir() else 'missing (warning)'}")
    print(f"  log level      {settings.log_level}")
    print(f"  mlflow         {settings.mlflow_tracking_uri}")
    db_ok = _check_database(settings) if check_db else True
    return 0 if py_ok and db_ok else 1


def _print_counts(schema: str, counts: dict[str, int]) -> None:
    for table, rows in counts.items():
        print(f"  {schema}.{table:<32} {rows:>10,}")


def _print_validation(results: list[CheckResult]) -> bool:
    print(format_report(results))
    return has_errors(results)


def _print_feature_summary(summaries: list[SplitSummary]) -> None:
    print("features.order_features by split:")
    for item in summaries:
        rate = "n/a" if item.late_rate is None else f"{item.late_rate:.1%}"
        counts = f"rows {item.rows:>8,}  labeled {item.labeled:>8,}"
        print(f"  {item.split:<12} {counts}  late {rate:>6}")


def cmd_db_init(settings: Settings) -> int:
    with connect(settings.database) as conn:
        init_database(PsycopgRunner(conn))
    print(f"schemas ready: {RAW_SCHEMA}, {PROCESSED_SCHEMA}")
    return 0


def cmd_ingest(settings: Settings, tables: Sequence[str] | None) -> int:
    with connect(settings.database) as conn:
        init_database(PsycopgRunner(conn))
        counts = load_raw(conn, settings.raw_dir, tables)
    print("raw tables loaded:")
    _print_counts(RAW_SCHEMA, counts)
    return 0


def cmd_build_processed(settings: Settings) -> int:
    with connect(settings.database) as conn:
        runner = PsycopgRunner(conn)
        build_processed(runner)
        counts = processed_row_counts(runner)
    print("processed tables built:")
    _print_counts(PROCESSED_SCHEMA, counts)
    return 0


def cmd_build_features(settings: Settings) -> int:
    with connect(settings.database) as conn:
        runner = PsycopgRunner(conn)
        build_features(runner)
        summaries = feature_summary(runner)
    _print_feature_summary(summaries)
    return 0


def cmd_mlflow_db_init(settings: Settings) -> int:
    name = settings.mlflow_db_name
    created = ensure_database(settings.database, name)
    print(f"database {name}: {'created' if created else 'already exists'}")
    return 0


def cmd_airflow_db_init(settings: Settings) -> int:
    name = settings.airflow_db_name
    created = ensure_database(settings.database, name)
    print(f"database {name}: {'created' if created else 'already exists'}")
    return 0


def cmd_mlflow_serve(settings: Settings) -> int:
    executable = shutil.which("mlflow")
    if executable is None:
        print("error: mlflow is not installed; run `make install`", file=sys.stderr)
        return 1
    artifacts_dir = (settings.data_dir / "mlflow-artifacts").resolve()
    args, extra_env = build_server_command(settings, artifacts_dir, executable)
    ensure_database(settings.database, settings.mlflow_db_name)
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    print(f"MLflow server on {settings.mlflow_tracking_uri} (Ctrl+C to stop)", flush=True)
    os.execvpe(executable, args, {**os.environ, **extra_env})


def cmd_train(
    settings: Settings,
    models: Sequence[str] | None,
    register: bool,
    tracking_uri: str | None,
) -> int:
    try:
        from olist_risk.training.runner import format_report, train_from_database
    except ImportError as exc:
        print(f"error: training dependencies are missing ({exc})", file=sys.stderr)
        print("run `make install` to install them", file=sys.stderr)
        return 1
    config = TrainConfig(models=tuple(models) if models else MODEL_KINDS, register=register)
    report = train_from_database(settings, config, tracking_uri)
    print(format_report(report))
    print(f"\nCompare the runs in the MLflow UI: {tracking_uri or settings.mlflow_tracking_uri}")
    return 1 if report.registration_error else 0


def cmd_experiment(
    settings: Settings, variants: Sequence[str] | None, tracking_uri: str | None
) -> int:
    try:
        from olist_risk.training.experiments import (
            experiments_from_database,
            format_experiment_report,
        )
    except ImportError as exc:
        print(f"error: training dependencies are missing ({exc})", file=sys.stderr)
        print("run `make install` to install them", file=sys.stderr)
        return 1
    names = tuple(variants) if variants else MODEL_KINDS
    results = experiments_from_database(settings, names, TrainConfig(), tracking_uri)
    print(format_experiment_report(results))
    print("\nPick the best variant by backtest lift, then train and register it once:")
    print("  olist-risk train --model <variant>")
    return 0


def cmd_build_dashboard(check: bool) -> int:
    target = Path(DASHBOARD_PATH)
    content = dashboard_json()
    if check:
        current = target.read_text(encoding="utf-8") if target.is_file() else ""
        if current != content:
            print(f"{target} is out of date; run `olist-risk build-dashboard`", file=sys.stderr)
            return 1
        print(f"{target} is up to date")
        return 0
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    print(f"wrote {target}")
    return 0


def cmd_traffic(
    settings: Settings, url: str, count: int, rate: float, drift: float, seed: int
) -> int:
    with connect(settings.database) as conn:
        payloads = fetch_orders(conn, count)
    print(f"sending {len(payloads)} orders to {url} (drift {drift:.0%}, {rate:g} per second)")
    summary = run_traffic(url, payloads, rate=rate, drift=drift, seed=seed)
    levels = ", ".join(f"{k} {v}" for k, v in sorted(summary.by_risk_level.items()))
    print(f"done in {summary.seconds:.1f}s: {summary.ok} ok, {summary.errors} errors")
    print(f"risk levels: {levels or 'none'}; high-risk share {summary.high_share:.1%}")
    print(f"mean predicted probability {summary.mean_probability:.3f}")
    return 1 if summary.errors else 0


def cmd_serve(settings: Settings, host: str, port: int) -> int:
    try:
        import uvicorn
    except ImportError as exc:
        print(f"error: serving dependencies are missing ({exc})", file=sys.stderr)
        print("run `make install` to install them", file=sys.stderr)
        return 1
    print(f"serving the {settings.model_alias!r} model from {settings.mlflow_tracking_uri}")
    uvicorn.run(
        "olist_risk.serving.app:create_app_from_env",
        factory=True,
        host=host,
        port=port,
        log_level=settings.log_level.lower(),
    )
    return 0


def cmd_smoke_test(settings: Settings, url: str) -> int:
    with connect(settings.database) as conn:
        payload = fetch_sample_payload(conn)
    result = run_smoke_test(url, payload)
    print(f"smoke test passed against {url}")
    for check in result.checks:
        print(f"  ok  {check}")
    return 0


def cmd_validate(settings: Settings) -> int:
    with connect(settings.database) as conn:
        results = validate(PsycopgRunner(conn))
    return 1 if _print_validation(results) else 0


def cmd_run(settings: Settings) -> int:
    with connect(settings.database) as conn:
        runner = PsycopgRunner(conn)
        init_database(runner)
        raw_counts = load_raw(conn, settings.raw_dir)
        build_processed(runner)
        processed_counts = processed_row_counts(runner)
        print("raw tables loaded:")
        _print_counts(RAW_SCHEMA, raw_counts)
        print("processed tables built:")
        _print_counts(PROCESSED_SCHEMA, processed_counts)
        print()
        interim = validate(runner, include_features=False)
        if has_errors(interim):
            print("data checks failed; features were not built\n")
            _print_validation(interim)
            return 1
        build_features(runner)
        summaries = feature_summary(runner)
        results = validate(runner, include_features=True)
    _print_feature_summary(summaries)
    print()
    return 1 if _print_validation(results) else 0


def main(
    argv: Sequence[str] | None = None,
    environ: MutableMapping[str, str] | None = None,
    dotenv_path: str | Path | None = ".env",
) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "version":
        return cmd_version()
    if args.command == "variants":
        return cmd_variants()
    if args.command == "build-dashboard":
        return cmd_build_dashboard(args.check)

    if dotenv_path is not None:
        load_dotenv(dotenv_path, environ)
    try:
        settings = Settings.from_env(environ)
    except SettingsError as exc:
        print(f"configuration error: {exc}", file=sys.stderr)
        return 1
    configure_logging(settings.log_level)

    try:
        if args.command == "doctor":
            return cmd_doctor(settings, check_db=args.db)
        if args.command == "db-init":
            return cmd_db_init(settings)
        if args.command == "ingest":
            return cmd_ingest(settings, args.tables)
        if args.command == "build-processed":
            return cmd_build_processed(settings)
        if args.command == "build-features":
            return cmd_build_features(settings)
        if args.command == "mlflow-db-init":
            return cmd_mlflow_db_init(settings)
        if args.command == "airflow-db-init":
            return cmd_airflow_db_init(settings)
        if args.command == "mlflow-serve":
            return cmd_mlflow_serve(settings)
        if args.command == "traffic":
            return cmd_traffic(settings, args.url, args.count, args.rate, args.drift, args.seed)
        if args.command == "serve":
            return cmd_serve(settings, args.host, args.port)
        if args.command == "smoke-test":
            return cmd_smoke_test(settings, args.url)
        if args.command == "experiment":
            return cmd_experiment(settings, args.variants, args.tracking_uri)
        if args.command == "train":
            return cmd_train(settings, args.models, not args.no_register, args.tracking_uri)
        if args.command == "validate":
            return cmd_validate(settings)
        if args.command == "run":
            return cmd_run(settings)
    except (SettingsError, IngestError, DatabaseError, TrainingError, SmokeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 2
