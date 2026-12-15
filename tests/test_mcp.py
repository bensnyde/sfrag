"""MCP tools (in-memory client) and API bearer auth."""
import os

import anyio
import pytest
from fastapi.testclient import TestClient

from sfrag import db, ingest
from sfrag.config import Settings
from sfrag.embeddings import FakeEmbedder


def test_bearer_auth_without_db(monkeypatch):
    from sfrag.api import BearerAuth
    from fastapi import FastAPI

    app = FastAPI()
    app.get("/healthz")(lambda: {"ok": True})
    app.get("/stats")(lambda: {"files": 0})
    app.add_middleware(BearerAuth, tokens=["good"])
    c = TestClient(app)
    assert c.get("/healthz").status_code == 200
    assert c.get("/stats").status_code == 401
    assert c.get("/stats", headers={"Authorization": "Bearer bad"}).status_code == 401
    assert c.get("/stats", headers={"Authorization": "bearer good"}).status_code == 200


def test_bearer_auth_fails_closed_when_tokens_empty():
    from sfrag.api import BearerAuth
    from fastapi import FastAPI

    app = FastAPI()
    app.get("/stats")(lambda: {"files": 0})
    app.add_middleware(BearerAuth, tokens=[], allow_unauthenticated=False)
    assert TestClient(app).get("/stats").status_code == 401

    app_dev = FastAPI()
    app_dev.get("/stats")(lambda: {"files": 0})
    app_dev.add_middleware(BearerAuth, tokens=[], allow_unauthenticated=True)
    assert TestClient(app_dev).get("/stats").status_code == 200


def test_mcp_fence_helpers():
    from sfrag.mcp_server import _fence, _fence_lang

    assert _fence("no backticks") == "```"
    assert _fence("has ``` inside") == "````"
    assert _fence_lang("force-app/main/default/lwc/a/a.html", "lwc", "<template/>") == "html"
    assert _fence_lang("force-app/main/default/objects/A/A.object-meta.xml", "object", "label: A") == "yaml"
    assert _fence_lang("force-app/main/default/objects/A/A.object-meta.xml", "object", "<CustomObject/>") == "xml"


@pytest.mark.skipif(not os.getenv("PGHOST"), reason="needs PGHOST for a pgvector database")
def test_mcp_tools(sfdx_repo):
    from mcp.client.client import Client
    from psycopg_pool import ConnectionPool
    from sfrag.api import _configure
    from sfrag.mcp_server import build_mcp_server

    s = Settings()
    s.repo_dir, s.git_sha, s.embedding_provider, s.table_prefix, s.reindex = (
        str(sfdx_repo), "feedface", "fake", "sfrag_mcp_test", True)
    s.embedding_dim = 256
    emb = FakeEmbedder(s)
    ingest.run(s, emb)
    s.reindex = False

    state = {"embedder": emb}
    try:
        with ConnectionPool("", min_size=1, max_size=2, configure=_configure,
                            kwargs={"autocommit": True}) as pool:
            state["pool"] = pool
            server = build_mcp_server(s, state)

            async def go():
                async with Client(server) as client:
                    names = {t.name for t in (await client.list_tools()).tools}
                    assert names == {"search_salesforce_code", "list_salesforce_metadata"}
                    r = await client.call_tool("search_salesforce_code",
                                               {"query": "commission rate percent field", "k": 3, "kinds": ["field"]})
                    text = r.content[0].text
                    assert "@ feedface" in text and "Commission_Rate__c.field-meta.xml" in text
                    r = await client.call_tool("list_salesforce_metadata", {"sobject": "Broker__c", "kind": "field"})
                    assert "type=Percent" in r.content[0].text

            anyio.run(go)
    finally:
        with db.connect(autocommit=True) as conn:
            conn.execute(db.drop_sql("sfrag_mcp_test"))
