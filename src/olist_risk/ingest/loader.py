"""Bulk-load the original CSV files into the raw schema with COPY.

Raw tables are a faithful copy of each file (all text). Each load is recorded in
``raw.load_log`` with the file hash, so any model result can be traced to its input data.
Headers are verified before anything is touched, so a wrong file fails fast.
"""

from __future__ import annotations

import csv
import hashlib
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from olist_risk.ingest.specs import (
    RAW_TABLES,
    TableSpec,
    get_spec,
    raw_copy_sql,
    raw_create_sql,
    raw_drop_sql,
)

logger = logging.getLogger(__name__)

CHUNK_BYTES = 1024 * 1024

LOG_INSERT_SQL = (
    "INSERT INTO raw.load_log (table_name, source_file, file_sha256, file_bytes, row_count) "
    "VALUES (%s, %s, %s, %s, %s)"
)


class IngestError(RuntimeError):
    """The source files are missing or do not look like the Olist dataset."""


def resolve_source(raw_dir: Path, spec: TableSpec) -> Path:
    path = raw_dir / spec.filename
    if not path.is_file():
        raise IngestError(
            f"missing file {path}. Download the Olist dataset from Kaggle "
            f"(olistbr/brazilian-ecommerce) and unzip it into {raw_dir}."
        )
    return path


def read_header(path: Path) -> list[str]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return next(csv.reader(handle), [])


def check_header(path: Path, spec: TableSpec) -> None:
    header = read_header(path)
    if tuple(header) != spec.columns:
        raise IngestError(
            f"{path.name}: unexpected header.\n"
            f"  expected: {list(spec.columns)}\n"
            f"  got:      {header}"
        )


def sha256_file(path: Path, chunk_bytes: int = CHUNK_BYTES) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_bytes):
            digest.update(chunk)
    return digest.hexdigest()


def load_raw_table(conn: Any, spec: TableSpec, raw_dir: Path) -> int:
    """Recreate ``raw.<table>`` from its CSV. Returns the number of loaded rows."""
    path = resolve_source(raw_dir, spec)
    check_header(path, spec)
    digest = sha256_file(path)
    size = path.stat().st_size

    with conn.cursor() as cur:
        cur.execute(raw_drop_sql(spec))
        cur.execute(raw_create_sql(spec))
        with cur.copy(raw_copy_sql(spec)) as copy, path.open("rb") as handle:
            while chunk := handle.read(CHUNK_BYTES):
                copy.write(chunk)
        cur.execute(f"SELECT count(*) FROM raw.{spec.name}")
        rows = int(cur.fetchone()[0])
        cur.execute(LOG_INSERT_SQL, (spec.name, path.name, digest, size, rows))
    logger.info("loaded raw.%s: %d rows from %s", spec.name, rows, path.name)
    return rows


def load_raw(
    conn: Any,
    raw_dir: Path,
    names: Sequence[str] | None = None,
) -> dict[str, int]:
    """Load all (or the named) raw tables. Fails before any change if a file is wrong."""
    specs = [get_spec(name) for name in names] if names else list(RAW_TABLES)
    for spec in specs:
        check_header(resolve_source(raw_dir, spec), spec)
    return {spec.name: load_raw_table(conn, spec, raw_dir) for spec in specs}
