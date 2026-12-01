"""PostgreSQL + pgvector cache of finished authenticity reports.

A report is reused when the same text (hash) was analysed with the same pipeline version and
the image fingerprint is within MAX_DISTANCE (cosine). This skips the CNN and, above all, the
slow LLM call for repeated uploads.
"""

import os

import numpy as np
import psycopg
from pgvector.psycopg import register_vector
from psycopg.conninfo import make_conninfo
from psycopg.types.json import Jsonb

from src.database.fingerprint import FINGERPRINT_DIM, MAX_DISTANCE


class ReportCache:
    def __init__(self, conninfo: str):
        self.conninfo = conninfo

    @classmethod
    def from_env(cls) -> "ReportCache":
        return cls(
            make_conninfo(
                host=os.getenv("POSTGRES_HOST", "localhost"),
                port=os.getenv("POSTGRES_PORT", "5432"),
                dbname=os.getenv("POSTGRES_DB", "veritas"),
                user=os.getenv("POSTGRES_USER", "veritas"),
                password=os.getenv("POSTGRES_PASSWORD", ""),
                connect_timeout=2,
            )
        )

    def ensure_schema(self) -> None:
        with psycopg.connect(self.conninfo, autocommit=True) as conn:
            conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
            conn.execute(f"""
                CREATE TABLE IF NOT EXISTS analysis_cache (
                    id BIGSERIAL PRIMARY KEY,
                    fingerprint vector({FINGERPRINT_DIM}) NOT NULL,
                    text_hash TEXT NOT NULL,
                    pipeline_version TEXT NOT NULL,
                    report JSONB NOT NULL,
                    hits INTEGER NOT NULL DEFAULT 0,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
                )""")
            conn.execute(
                "CREATE INDEX IF NOT EXISTS analysis_cache_lookup "
                "ON analysis_cache (text_hash, pipeline_version)"
            )

    def _connect(self):
        conn = psycopg.connect(self.conninfo, autocommit=True)
        register_vector(conn)
        return conn

    def lookup(self, fingerprint, text_hash: str, version: str) -> dict | None:
        vec = np.asarray(fingerprint, dtype=np.float32)
        with self._connect() as conn:
            row = conn.execute(
                "SELECT id, report, fingerprint <=> %s AS distance FROM analysis_cache "
                "WHERE text_hash = %s AND pipeline_version = %s ORDER BY distance LIMIT 1",
                (vec, text_hash, version),
            ).fetchone()
            if row is None or row[2] > MAX_DISTANCE:
                return None
            conn.execute("UPDATE analysis_cache SET hits = hits + 1 WHERE id = %s", (row[0],))
            return row[1]

    def store(self, fingerprint, text_hash: str, version: str, report: dict) -> None:
        vec = np.asarray(fingerprint, dtype=np.float32)
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO analysis_cache (fingerprint, text_hash, pipeline_version, report) "
                "VALUES (%s, %s, %s, %s)",
                (vec, text_hash, version, Jsonb(report)),
            )
