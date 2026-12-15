"""Embedding job: walk the checked-out repo, chunk changed files, embed, upsert into pgvector.

Incremental by file content hash, so a run after a small merge only re-embeds what changed.
Deleted files are removed from the index. Safe to run concurrently (advisory lock).

    python -m sfrag.ingest            # uses env config
"""
from __future__ import annotations

import hashlib
import logging
import os
import sys
import time
from pathlib import Path

from . import db
from .chunking import CHUNKER_VERSION, Chunk, PathFilter, chunk_file
from .config import Settings
from .embeddings import Embedder, build_embedder

log = logging.getLogger("sfrag.ingest")

# Files are written to the DB in groups so one transaction never holds too much.
FLUSH_EVERY_CHUNKS = 256


def discover(s: Settings) -> dict[str, Path]:
    root = Path(s.repo_dir)
    if not root.is_dir():
        raise SystemExit(f"REPO_DIR {root} does not exist")
    keep = PathFilter(s.include, s.exclude)
    found: dict[str, Path] = {}
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        rel_dir = Path(dirpath).relative_to(root).as_posix()
        kept_dirs: list[str] = []
        for d in sorted(dirnames):
            full_d = Path(dirpath) / d
            if full_d.is_symlink():
                continue
            child_rel = d if rel_dir == "." else f"{rel_dir}/{d}"
            if keep.is_excluded_dir(child_rel):
                continue
            kept_dirs.append(d)
        dirnames[:] = kept_dirs
        for fname in filenames:
            path = Path(dirpath) / fname
            if path.is_symlink() or not path.is_file():
                continue
            rel = fname if rel_dir == "." else f"{rel_dir}/{fname}"
            if keep(rel) and path.stat().st_size <= s.max_file_bytes:
                found[rel] = path
    return found


def file_hash(data: bytes, s: Settings, model_name: str) -> str:
    # Chunking settings are part of the hash so changing them re-chunks everything.
    h = hashlib.sha256()
    h.update(f"{model_name}|{s.chunk_max_chars}|{s.chunk_overlap_chars}|{CHUNKER_VERSION}\n".encode())
    h.update(data)
    return h.hexdigest()


def run(s: Settings, embedder: Embedder | None = None) -> dict:
    started = time.monotonic()
    own_embedder = embedder is None
    embedder = embedder or build_embedder(s)
    git_sha = s.resolved_git_sha()
    files = discover(s)
    log.info("discovered %d candidate files in %s (sha=%s)", len(files), s.repo_dir, git_sha)

    conn = db.connect()
    try:
        lock_key = db.ingest_lock_key(s.table_prefix)
        got_lock = conn.execute("SELECT pg_try_advisory_lock(%s)", (lock_key,)).fetchone()[0]
        conn.commit()
        if not got_lock:
            log.info("another ingest is running for %s; waiting for lock", s.table_prefix)
            try:
                conn.execute("SET lock_timeout = '600s'")
                conn.execute("SELECT pg_advisory_lock(%s)", (lock_key,))
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.execute("RESET lock_timeout")
                conn.commit()

        if s.reindex:
            target_prefix = db.prepare_staging_schema(conn, s.table_prefix, embedder.dim, embedder.name)
            existing: dict[str, str] = {}
            removed: list[str] = []
        else:
            db.ensure_schema(conn, s, embedder.name, embedder.dim)
            target_prefix = s.table_prefix
            existing = db.indexed_files(conn, target_prefix)
            conn.commit()
            removed = sorted(set(existing) - set(files))
            with conn.transaction():
                db.delete_files(conn, target_prefix, removed)

        pending: list[tuple[str, str, list[Chunk]]] = []
        pending_chunks = 0
        stats = {"files_seen": len(files), "files_changed": 0, "files_unchanged": 0,
                 "files_removed": len(removed), "chunks_written": 0, "errors": 0}

        def flush() -> None:
            nonlocal pending, pending_chunks
            if not pending:
                return
            texts = [c.text for _, _, chunks in pending for c in chunks]
            vectors = embedder.embed_documents(texts) if texts else []
            it = iter(vectors)
            with conn.transaction():
                for rel, fh, chunks in pending:
                    rows = [(c.text, c.metadata, next(it)) for c in chunks]
                    db.replace_file(conn, target_prefix, rel, fh, git_sha, rows)
                    stats["chunks_written"] += len(rows)
            log.info("flushed %d files / %d chunks", len(pending), len(texts))
            pending, pending_chunks = [], 0

        for rel in sorted(files):
            data = files[rel].read_bytes()
            fh = file_hash(data, s, embedder.name)
            if existing.get(rel) == fh:
                stats["files_unchanged"] += 1
                continue
            try:
                text = data.decode("utf-8", errors="replace")
                chunks = chunk_file(rel, text, s.chunk_max_chars, s.chunk_overlap_chars)
            except Exception:  # one bad file shouldn't sink the run
                log.exception("failed to chunk %s", rel)
                stats["errors"] += 1
                continue
            pending.append((rel, fh, chunks))
            pending_chunks += len(chunks)
            stats["files_changed"] += 1
            if pending_chunks >= FLUSH_EVERY_CHUNKS:
                flush()
        flush()

        if git_sha and stats["errors"] == 0:
            with conn.transaction():
                conn.execute(
                    f"INSERT INTO {target_prefix}_meta (key, value) VALUES ('last_indexed_sha', %s) "
                    "ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value", (git_sha,))

        if s.reindex:
            if stats["errors"] == 0:
                db.finalize_staging_swap(conn, s.table_prefix, target_prefix)
            else:
                log.error("reindex encountered %d error(s); dropping staging tables and keeping live index intact",
                          stats["errors"])
                with conn.transaction():
                    conn.execute(db.drop_sql(target_prefix))
        else:
            with conn.transaction():
                conn.execute(f"ANALYZE {target_prefix}_chunks")

        stats["seconds"] = round(time.monotonic() - started, 1)
        log.info("done: %s", stats)
        return stats
    finally:
        conn.close()  # also releases the advisory lock
        if own_embedder and hasattr(embedder, "close"):
            embedder.close()


def main() -> int:
    logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"), format="%(asctime)s %(levelname)s %(name)s %(message)s")
    stats = run(Settings())
    # Fail the Job if anything couldn't be chunked, so CI surfaces it.
    return 1 if stats.get("errors") else 0


if __name__ == "__main__":
    sys.exit(main())
