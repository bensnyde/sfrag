"""pgvector schema and queries."""
from __future__ import annotations

import hashlib
import json
import math
import re
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import PurePosixPath

import numpy as np
import psycopg
import psycopg.errors
from pgvector.psycopg import register_vector
from psycopg.types.json import Jsonb

from .config import Settings


def ingest_lock_key(prefix: str) -> int:
    digest = hashlib.blake2b(f"sfrag:ingest:{prefix}".encode(), digest_size=8).digest()
    return int.from_bytes(digest, "big", signed=True)


def _escape_like(val: str) -> str:
    return val.replace("\\", "\\\\").replace("%", r"\%").replace("_", r"\_")


class IndexNotReady(RuntimeError):
    """The tables don't exist yet: first ingest hasn't run, or a REINDEX is rebuilding them."""


@contextmanager
def _index_ready():
    try:
        yield
    except psycopg.errors.UndefinedTable as exc:
        raise IndexNotReady("The index has not been built yet (or is being rebuilt). "
                            "Run the embedding Job and try again.") from exc


def connect(autocommit: bool = False) -> psycopg.Connection:
    """Connect using libpq env vars (PGHOST, PGUSER, PGPASSWORD, ...)."""
    conn = psycopg.connect("", autocommit=autocommit)
    ensure_extension(conn)
    register_vector(conn)
    return conn


def ensure_extension(conn: psycopg.Connection) -> None:
    """Create pgvector if missing. A no-op when the init script already created it,
    so the app role doesn't need superuser in that case."""
    try:
        with conn.transaction():
            conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    except psycopg.errors.InsufficientPrivilege as exc:
        raise RuntimeError("pgvector extension is missing and this role cannot create it; "
                           "run CREATE EXTENSION vector as a superuser") from exc


def indexes_sql(prefix: str) -> str:
    return f"""
CREATE INDEX IF NOT EXISTS {prefix}_chunks_embedding_hnsw
    ON {prefix}_chunks USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64);
CREATE INDEX IF NOT EXISTS {prefix}_chunks_kind_idx ON {prefix}_chunks ((metadata->>'kind'));
CREATE INDEX IF NOT EXISTS {prefix}_chunks_path_idx ON {prefix}_chunks (source_path text_pattern_ops);
"""


def schema_sql(prefix: str, dim: int, *, with_indexes: bool = True) -> str:
    sql = f"""
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS {prefix}_meta (
    key   text PRIMARY KEY,
    value text NOT NULL
);

CREATE TABLE IF NOT EXISTS {prefix}_files (
    source_path text PRIMARY KEY,
    file_hash   text NOT NULL,
    git_sha     text,
    indexed_at  timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS {prefix}_chunks (
    id          bigserial PRIMARY KEY,
    source_path text NOT NULL,
    chunk_index int  NOT NULL,
    content     text NOT NULL,
    metadata    jsonb NOT NULL DEFAULT '{{}}'::jsonb,
    embedding   vector({dim}) NOT NULL,
    CONSTRAINT {prefix}_chunks_file_fk FOREIGN KEY (source_path) REFERENCES {prefix}_files(source_path) ON DELETE CASCADE,
    CONSTRAINT {prefix}_chunks_uq UNIQUE (source_path, chunk_index)
);
"""
    if with_indexes:
        sql += indexes_sql(prefix)
    return sql


def drop_sql(prefix: str) -> str:
    return f"DROP TABLE IF EXISTS {prefix}_chunks, {prefix}_files, {prefix}_meta CASCADE;"


def _check_dim(dim: int) -> None:
    if dim > 2000:
        raise ValueError(
            f"EMBEDDING_DIM={dim}, but pgvector HNSW indexes support at most 2000 dimensions. "
            "For text-embedding-3-large set EMBEDDING_DIM=1536 (or lower) and EMBEDDING_SEND_DIMENSIONS=true.")


def ensure_schema(conn: psycopg.Connection, s: Settings, model_name: str, dim: int) -> None:
    """Create tables; refuse to mix vectors from different models unless REINDEX=true."""
    p = s.table_prefix
    _check_dim(dim)
    with conn.transaction():
        exists = conn.execute("SELECT to_regclass(%s)", (f"{p}_meta",)).fetchone()[0]
        if exists:
            rows = dict(conn.execute(f"SELECT key, value FROM {p}_meta").fetchall())
            stored = (rows.get("embedding_model"), rows.get("embedding_dim"))
            if stored != (None, None) and stored != (model_name, str(dim)):
                if not s.reindex:
                    raise RuntimeError(
                        f"Index was built with {stored[0]} ({stored[1]}-d) but this run uses {model_name} "
                        f"({dim}-d). Re-run with REINDEX=true to rebuild."
                    )
        if s.reindex:
            conn.execute(drop_sql(p))
        conn.execute(schema_sql(p, dim))
        conn.execute(
            f"INSERT INTO {p}_meta (key, value) VALUES ('embedding_model', %s), ('embedding_dim', %s) "
            "ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value",
            (model_name, str(dim)),
        )


def prepare_staging_schema(conn: psycopg.Connection, prefix: str, dim: int, model_name: str) -> str:
    """Create empty staging tables without indexes for a zero-downtime REINDEX."""
    _check_dim(dim)
    stage = f"{prefix}_r"
    with conn.transaction():
        conn.execute(drop_sql(stage))
        conn.execute(schema_sql(stage, dim, with_indexes=False))
        conn.execute(
            f"INSERT INTO {stage}_meta (key, value) VALUES ('embedding_model', %s), ('embedding_dim', %s) "
            "ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value",
            (model_name, str(dim)),
        )
    return stage


def finalize_staging_swap(conn: psycopg.Connection, prefix: str, stage: str) -> None:
    """Build indexes on staging tables, then atomically swap them into the live prefix."""
    with conn.transaction():
        conn.execute(indexes_sql(stage))
        conn.execute(f"ANALYZE {stage}_chunks")
    with conn.transaction():
        conn.execute(drop_sql(prefix))
        conn.execute(f"ALTER TABLE {stage}_meta RENAME TO {prefix}_meta")
        conn.execute(f"ALTER TABLE {stage}_files RENAME TO {prefix}_files")
        conn.execute(f"ALTER TABLE {stage}_chunks RENAME TO {prefix}_chunks")
        conn.execute(f"ALTER TABLE {prefix}_meta RENAME CONSTRAINT {stage}_meta_pkey TO {prefix}_meta_pkey")
        conn.execute(f"ALTER TABLE {prefix}_files RENAME CONSTRAINT {stage}_files_pkey TO {prefix}_files_pkey")
        conn.execute(f"ALTER TABLE {prefix}_chunks RENAME CONSTRAINT {stage}_chunks_pkey TO {prefix}_chunks_pkey")
        conn.execute(f"ALTER TABLE {prefix}_chunks RENAME CONSTRAINT {stage}_chunks_file_fk TO {prefix}_chunks_file_fk")
        conn.execute(f"ALTER TABLE {prefix}_chunks RENAME CONSTRAINT {stage}_chunks_uq TO {prefix}_chunks_uq")
        conn.execute(f"ALTER SEQUENCE {stage}_chunks_id_seq RENAME TO {prefix}_chunks_id_seq")
        conn.execute(f"ALTER INDEX {stage}_chunks_embedding_hnsw RENAME TO {prefix}_chunks_embedding_hnsw")
        conn.execute(f"ALTER INDEX {stage}_chunks_kind_idx RENAME TO {prefix}_chunks_kind_idx")
        conn.execute(f"ALTER INDEX {stage}_chunks_path_idx RENAME TO {prefix}_chunks_path_idx")


def indexed_files(conn: psycopg.Connection, prefix: str) -> dict[str, str]:
    return dict(conn.execute(f"SELECT source_path, file_hash FROM {prefix}_files").fetchall())


def delete_files(conn: psycopg.Connection, prefix: str, paths: list[str]) -> None:
    if paths:
        conn.execute(f"DELETE FROM {prefix}_files WHERE source_path = ANY(%s)", (paths,))


def replace_file(conn: psycopg.Connection, prefix: str, path: str, file_hash: str, git_sha: str | None,
                 chunks: list[tuple[str, dict, np.ndarray]]) -> None:
    conn.execute(
        f"""INSERT INTO {prefix}_files (source_path, file_hash, git_sha, indexed_at)
            VALUES (%s, %s, %s, now())
            ON CONFLICT (source_path) DO UPDATE
              SET file_hash = EXCLUDED.file_hash, git_sha = EXCLUDED.git_sha, indexed_at = now()""",
        (path, file_hash, git_sha),
    )
    conn.execute(f"DELETE FROM {prefix}_chunks WHERE source_path = %s", (path,))
    with conn.cursor() as cur:
        cur.executemany(
            f"INSERT INTO {prefix}_chunks (source_path, chunk_index, content, metadata, embedding) "
            "VALUES (%s, %s, %s, %s, %s)",
            [(path, i, text, Jsonb(meta), vec) for i, (text, meta, vec) in enumerate(chunks)],
        )


@dataclass
class Hit:
    source_path: str
    chunk_index: int
    content: str
    metadata: dict
    score: float

    def as_dict(self) -> dict:
        return {"source_path": self.source_path, "chunk_index": self.chunk_index, "score": round(self.score, 4),
                "metadata": self.metadata, "content": self.content}


def search(conn: psycopg.Connection, s: Settings, query_vec: np.ndarray, k: int = 8,
           kinds: list[str] | None = None, path_prefix: str | None = None,
           include_tests: bool = True) -> list[Hit]:
    p = s.table_prefix
    where, params = [], []
    if kinds:
        where.append("metadata->>'kind' = ANY(%s)")
        params.append(kinds)
    if path_prefix:
        where.append(r"source_path LIKE %s ESCAPE '\'")
        params.append(_escape_like(path_prefix) + "%")
    if not include_tests:
        where.append("metadata->>'is_test' IS DISTINCT FROM 'true'")
    where_sql = f"WHERE {' AND '.join(where)}" if where else ""

    ef = min(1000, max(1, int(s.hnsw_ef_search), k))
    with _index_ready(), conn.transaction():
        conn.execute(f"SET LOCAL hnsw.ef_search = {ef}")
        if where:
            # pgvector >= 0.8: keep scanning the HNSW graph until enough rows pass the filter.
            conn.execute("SET LOCAL hnsw.iterative_scan = relaxed_order")
        rows = conn.execute(
            f"""SELECT source_path, chunk_index, content, metadata, 1 - (embedding <=> %s) AS score
                FROM {p}_chunks {where_sql}
                ORDER BY embedding <=> %s
                LIMIT %s""",
            [query_vec, *params, query_vec, k],
        ).fetchall()
    hits: list[Hit] = []
    for r in rows:
        score = float(r[4])
        if math.isnan(score):
            score = 0.0
        meta = r[3] if isinstance(r[3], dict) else json.loads(r[3])
        hits.append(Hit(r[0], r[1], r[2], meta, score))
    # relaxed_order iterative scans may return rows slightly out of order; restore strict ranking.
    return sorted(hits, key=lambda h: h.score, reverse=True)


def list_metadata(conn: psycopg.Connection, s: Settings, kind: str | None = None, sobject: str | None = None,
                  name_contains: str | None = None, limit: int = 100) -> list[dict]:
    """Exact (non-vector) listing of indexed components, e.g. every field on Broker__c."""
    p = s.table_prefix
    where, params = ["chunk_index = 0"], []
    if kind:
        where.append("metadata->>'kind' = %s")
        params.append(kind)
    if sobject:
        where.append("lower(metadata->>'sobject') = lower(%s)")
        params.append(sobject)
    if name_contains:
        where.append(r"(metadata->>'api_name' ILIKE %s ESCAPE '\' OR metadata->>'component' ILIKE %s ESCAPE '\'"
                     r" OR source_path ILIKE %s ESCAPE '\')")
        like = "%" + _escape_like(name_contains) + "%"
        params += [like, like, like]
    with _index_ready():
        rows = conn.execute(
            f"""SELECT source_path, metadata, content FROM {p}_chunks
                WHERE {' AND '.join(where)} ORDER BY source_path LIMIT %s""",
            [*params, limit],
        ).fetchall()
    out = []
    for path, raw_meta, content in rows:
        meta = raw_meta if isinstance(raw_meta, dict) else json.loads(raw_meta)
        name = meta.get("api_name") or meta.get("component") or PurePosixPath(path).name
        item = {"path": path, "kind": meta.get("kind"), "name": name}
        if meta.get("sobject"):
            item["sobject"] = meta["sobject"]
        # Flattened metadata XML has top-level "label: ..." / "type: ..." lines; surface them for fields etc.
        for key in ("label", "type", "description"):
            hit = re.search(rf"(?m)^{key}: (.+)$", content)
            if hit:
                item[key] = hit.group(1)[:200]
        out.append(item)
    return out


def index_info(conn: psycopg.Connection, s: Settings) -> dict:
    p = s.table_prefix
    with _index_ready():
        meta = dict(conn.execute(f"SELECT key, value FROM {p}_meta").fetchall())
        files, chunks = conn.execute(
            f"SELECT (SELECT count(*) FROM {p}_files), (SELECT count(*) FROM {p}_chunks)").fetchone()
    return {"files": files, "chunks": chunks, **meta}
