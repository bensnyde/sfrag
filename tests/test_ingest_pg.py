"""End-to-end against a real Postgres with pgvector. Skipped unless PGHOST is set.

GitLab CI runs this with a pgvector service container; locally:
    PGHOST=localhost PGUSER=postgres PGPASSWORD=... PGDATABASE=sfrag_test pytest
"""
import math
import os

import numpy as np
import pytest

from sfrag import db, ingest
from sfrag.config import Settings
from sfrag.embeddings import FakeEmbedder

pytestmark = pytest.mark.skipif(not os.getenv("PGHOST"), reason="needs PGHOST for a pgvector database")


def make_settings(repo, **kw) -> Settings:
    s = Settings()
    s.repo_dir = str(repo)
    s.git_sha = "abc123"
    s.embedding_provider = "fake"
    s.table_prefix = "sfrag_test"
    s.reindex = False
    for k, v in kw.items():
        setattr(s, k, v)
    return s


@pytest.fixture(autouse=True)
def clean_tables():
    with db.connect(autocommit=True) as conn:
        conn.execute(db.drop_sql("sfrag_test"))
    yield


def test_full_then_incremental(sfdx_repo):
    s = make_settings(sfdx_repo)
    emb = FakeEmbedder(s)

    first = ingest.run(s, emb)
    assert first["files_changed"] == 4  # cls, field, lwc js, README (profile + cls-meta excluded)
    assert first["chunks_written"] >= 4

    second = ingest.run(s, emb)
    assert second["files_changed"] == 0 and second["files_unchanged"] == 4

    # edit one file, delete another
    cls = sfdx_repo / "force-app/main/default/classes/CommissionService.cls"
    cls.write_text(cls.read_text().replace("0.05", "0.06"))
    (sfdx_repo / "README.md").unlink()
    third = ingest.run(s, emb)
    assert third["files_changed"] == 1 and third["files_removed"] == 1

    with db.connect() as conn:
        paths = {r[0] for r in conn.execute("SELECT DISTINCT source_path FROM sfrag_test_chunks")}
        assert "README.md" not in paths
        hits = db.search(conn, s, emb.embed_query("broker commission rate percent field"), k=3)
        assert hits and hits[0].source_path.endswith("Commission_Rate__c.field-meta.xml")
        only_lwc = db.search(conn, s, emb.embed_query("commission"), k=5, kinds=["lwc"])
        assert only_lwc and all(h.metadata["kind"] == "lwc" for h in only_lwc)


def test_model_change_requires_reindex(sfdx_repo):
    s = make_settings(sfdx_repo)
    ingest.run(s, FakeEmbedder(s))

    s2 = make_settings(sfdx_repo, embedding_dim=128)
    with pytest.raises(RuntimeError, match="REINDEX"):
        ingest.run(s2, FakeEmbedder(s2))

    s3 = make_settings(sfdx_repo, embedding_dim=128, reindex=True)
    assert ingest.run(s3, FakeEmbedder(s3))["files_changed"] == 4


def test_search_before_first_ingest_is_index_not_ready():
    s = make_settings("/nonexistent")
    with db.connect() as conn, pytest.raises(db.IndexNotReady):
        db.search(conn, s, FakeEmbedder(s).embed_query("x"), k=3)


def test_consecutive_reindex_swaps_and_query_edge_cases(sfdx_repo):
    s = make_settings(sfdx_repo, reindex=True)
    emb = FakeEmbedder(s)
    assert ingest.run(s, emb)["files_changed"] == 4
    # Second consecutive REINDEX=true must succeed without constraint/index/sequence name collisions.
    assert ingest.run(s, emb)["files_changed"] == 4

    with db.connect() as conn:
        # Backslash in LIKE / ILIKE patterns is escaped properly.
        assert db.search(conn, s, emb.embed_query("commission"), k=3, path_prefix=r"force-app\bad") == []
        # list_metadata returns filename for docs and matches name_contains.
        docs = db.list_metadata(conn, s, kind="doc", name_contains="README")
        assert docs and docs[0]["name"] == "README.md"
        # Zero-vector query never yields NaN scores.
        zero = np.zeros(s.embedding_dim, dtype=np.float32)
        hits = db.search(conn, s, zero, k=3)
        assert all(not math.isnan(h.score) for h in hits)
