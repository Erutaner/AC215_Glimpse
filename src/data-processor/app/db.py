"""Thin psycopg3 helpers for the processor."""

from __future__ import annotations

import logging
import time
from contextlib import contextmanager
from typing import Any, Iterator

import psycopg
from psycopg.rows import dict_row

from . import config

log = logging.getLogger("glimpse.processor.db")


def connect(retries: int = 30, delay: float = 2.0) -> psycopg.Connection:
    last: Exception | None = None
    for _ in range(retries):
        try:
            return psycopg.connect(config.DATABASE_URL, row_factory=dict_row, autocommit=False)
        except psycopg.OperationalError as e:
            last = e
            time.sleep(delay)
    raise RuntimeError(f"could not connect to Postgres: {last}")


@contextmanager
def tx(conn: psycopg.Connection) -> Iterator[psycopg.Cursor]:
    with conn.cursor() as cur:
        try:
            yield cur
            conn.commit()
        except Exception:
            conn.rollback()
            raise


def known_paths(conn: psycopg.Connection) -> set[str]:
    with conn.cursor() as cur:
        cur.execute("SELECT rel_path FROM photos UNION ALL SELECT rel_path FROM photo_aliases")
        return {r["rel_path"] for r in cur.fetchall()}


def photo_id_for_sha(conn: psycopg.Connection, sha256: str) -> str | None:
    with conn.cursor() as cur:
        cur.execute("SELECT id FROM photos WHERE sha256 = %s", (sha256,))
        row = cur.fetchone()
        return row["id"] if row else None


def insert_alias(cur: psycopg.Cursor, rel_path: str, photo_id: str, sha256: str) -> None:
    cur.execute(
        "INSERT INTO photo_aliases (rel_path, photo_id, sha256) VALUES (%s, %s, %s) ON CONFLICT (rel_path) DO NOTHING",
        (rel_path, photo_id, sha256),
    )


def insert_photo(cur: psycopg.Cursor, row: dict[str, Any]) -> None:
    cols = list(row.keys())
    placeholders = ", ".join(["%s"] * len(cols))
    updates = ", ".join(f"{c} = EXCLUDED.{c}" for c in cols if c != "id")
    cur.execute(
        f"INSERT INTO photos ({', '.join(cols)}) VALUES ({placeholders}) ON CONFLICT (id) DO UPDATE SET {updates}",
        [row[c] for c in cols],
    )


def all_photos_for_grouping(conn: psycopg.Connection) -> list[dict[str, Any]]:
    with conn.cursor() as cur:
        cur.execute(
            """SELECT id, taken_at, lat, lon, phash, dhash, quality, is_screenshot, place, city, country, dup_group_id
               FROM photos WHERE deleted_at IS NULL ORDER BY taken_at NULLS LAST, id"""
        )
        return cur.fetchall()


def start_run(conn: psycopg.Connection, mode: str, embed_model: str | None, data_version: str | None) -> int:
    with tx(conn) as cur:
        cur.execute(
            "INSERT INTO ingest_runs (mode, embed_model, data_version) VALUES (%s, %s, %s) RETURNING id",
            (mode, embed_model, data_version),
        )
        return cur.fetchone()["id"]


def finish_run(conn: psycopg.Connection, run_id: int, **counts: Any) -> None:
    sets = ", ".join(f"{k} = %s" for k in counts)
    with tx(conn) as cur:
        cur.execute(f"UPDATE ingest_runs SET finished_at = now(), {sets} WHERE id = %s", [*counts.values(), run_id])
