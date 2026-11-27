-- Schemas and the load log. Safe to run repeatedly.
--   raw        untouched copy of the source files (all text) plus the load log
--   processed  typed, cleaned tables derived from raw (rebuilt from scratch every time)

CREATE SCHEMA IF NOT EXISTS raw;
CREATE SCHEMA IF NOT EXISTS processed;

CREATE TABLE IF NOT EXISTS raw.load_log (
    id          bigserial PRIMARY KEY,
    table_name  text        NOT NULL,
    source_file text        NOT NULL,
    file_sha256 text        NOT NULL,
    file_bytes  bigint      NOT NULL,
    row_count   bigint      NOT NULL,
    loaded_at   timestamptz NOT NULL DEFAULT now()
);
