"""Command-line interface: ``olist-risk <command>``.

Commands are added part by part (ingest, features, train, serve, ...).
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import MutableMapping, Sequence
from pathlib import Path

from olist_risk import __version__
from olist_risk.constants import MIN_PYTHON
from olist_risk.logging_setup import configure_logging
from olist_risk.settings import Settings, SettingsError, load_dotenv


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="olist-risk", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("version", help="Print the package version.")
    sub.add_parser("doctor", help="Check the environment and print the effective configuration.")
    return parser


def cmd_version() -> int:
    print(f"olist-risk {__version__}")
    return 0


def cmd_doctor(settings: Settings) -> int:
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
    return 0 if py_ok else 1


def main(
    argv: Sequence[str] | None = None,
    environ: MutableMapping[str, str] | None = None,
    dotenv_path: str | Path | None = ".env",
) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "version":
        return cmd_version()

    if dotenv_path is not None:
        load_dotenv(dotenv_path, environ)
    try:
        settings = Settings.from_env(environ)
    except SettingsError as exc:
        print(f"configuration error: {exc}", file=sys.stderr)
        return 1
    configure_logging(settings.log_level)

    if args.command == "doctor":
        return cmd_doctor(settings)
    return 2
