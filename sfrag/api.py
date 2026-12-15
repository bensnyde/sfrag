"""Query service: retrieval (/search), retrieval-augmented answers (/ask), and an MCP endpoint (/mcp)
for coding agents such as Devin.

    uvicorn sfrag.api:app --host 0.0.0.0 --port 8080
"""
from __future__ import annotations

import hmac
import logging
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse
from pgvector.psycopg import register_vector
from psycopg_pool import ConnectionPool
from pydantic import BaseModel, Field

from . import db
from .config import Settings
from .embeddings import build_embedder
from .mcp_server import build_mcp_server

log = logging.getLogger("sfrag.api")

SYSTEM_PROMPT = """You are an assistant for a Salesforce Sales Cloud codebase (Apex, LWC, Flows, object metadata).
Answer using only the context excerpts provided. Cite the file paths you relied on in square brackets,
e.g. [force-app/main/default/classes/AccountService.cls]. If the context does not contain the answer, say so
plainly and suggest where in the repo to look."""


def _configure(conn) -> None:
    register_vector(conn)


class BearerAuth:
    """Pure-ASGI bearer-token check (doesn't buffer streamed MCP responses).

    API_TOKENS is a comma-separated list, so tokens can be rotated or issued per team/tool.
    /healthz and /livez stay open for kubelet probes. When API_TOKENS is empty, requests are
    rejected unless ALLOW_UNAUTHENTICATED=true (local dev only).
    """

    OPEN_PATHS = {"/healthz", "/livez"}

    def __init__(self, app, tokens: list[str], allow_unauthenticated: bool = False):
        self.app = app
        self.tokens = [t.encode() for t in tokens if t]
        self.allow_unauthenticated = allow_unauthenticated

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["path"] in self.OPEN_PATHS:
            return await self.app(scope, receive, send)
        if not self.tokens:
            if self.allow_unauthenticated:
                return await self.app(scope, receive, send)
            await send({"type": "http.response.start", "status": 401,
                        "headers": [(b"content-type", b"application/json"), (b"www-authenticate", b"Bearer")]})
            await send({"type": "http.response.body", "body": b'{"detail":"missing or invalid bearer token"}'})
            return
        auth = dict(scope["headers"]).get(b"authorization", b"")
        token = auth[7:].strip() if auth[:7].lower() == b"bearer " else b""
        if token and any(hmac.compare_digest(token, t) for t in self.tokens):
            return await self.app(scope, receive, send)
        await send({"type": "http.response.start", "status": 401,
                    "headers": [(b"content-type", b"application/json"), (b"www-authenticate", b"Bearer")]})
        await send({"type": "http.response.body", "body": b'{"detail":"missing or invalid bearer token"}'})


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=4000)
    k: int = Field(default=8, ge=1, le=50)
    kinds: list[str] | None = Field(default=None, description="e.g. apex_class, field, flow, lwc, doc")
    path_prefix: str | None = None
    include_tests: bool = False


class AskRequest(SearchRequest):
    max_tokens: int = Field(default=1024, ge=64, le=8192)


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings()
    state: dict = {}
    mcp = build_mcp_server(settings, state)
    # Stateless + JSON responses: any API replica can answer any MCP request, so no sticky sessions are needed.
    # host="0.0.0.0" turns off the SDK's localhost-only Host-header check; access is controlled by the bearer token below.
    mcp_app = mcp.streamable_http_app(streamable_http_path="/mcp", stateless_http=True, json_response=True,
                                      host="0.0.0.0")

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        if not settings.api_tokens:
            if not settings.allow_unauthenticated:
                raise RuntimeError("API_TOKENS must be set (or set ALLOW_UNAUTHENTICATED=true for local dev)")
            log.warning("API_TOKENS is empty and ALLOW_UNAUTHENTICATED=true; API authentication is DISABLED")
        try:
            state["embedder"] = build_embedder(settings)
            state["pool"] = ConnectionPool("", min_size=1, max_size=8, configure=_configure, open=True,
                                           kwargs={"autocommit": True})
            if settings.llm_base_url:
                headers = {"Authorization": f"Bearer {settings.llm_api_key}"} if settings.llm_api_key else {}
                state["llm_client"] = httpx.AsyncClient(
                    base_url=settings.llm_base_url.rstrip("/"), headers=headers, timeout=120
                )
            async with mcp.session_manager.run():
                yield
        finally:
            llm_client = state.pop("llm_client", None)
            if llm_client is not None:
                await llm_client.aclose()
            pool = state.pop("pool", None)
            if pool is not None:
                pool.close()
            embedder = state.pop("embedder", None)
            if embedder is not None and hasattr(embedder, "close"):
                embedder.close()

    app = FastAPI(title="Sales Cloud RAG", lifespan=lifespan)

    @app.exception_handler(db.IndexNotReady)
    async def _index_not_ready(_, exc: db.IndexNotReady):
        return JSONResponse(status_code=503, content={"detail": str(exc)})

    @app.get("/livez")
    def livez() -> dict:
        """Liveness: process is up. Deliberately doesn't touch Postgres, so a DB blip doesn't restart every pod."""
        return {"ok": True}

    def _retrieve(req: SearchRequest) -> list[db.Hit]:
        try:
            vec = state["embedder"].embed_query(req.query)
        except (httpx.HTTPError, RuntimeError) as exc:
            log.exception("embedding request failed")
            raise HTTPException(502, "embedding request failed") from exc
        with state["pool"].connection() as conn:
            return db.search(conn, settings, vec, req.k, req.kinds, req.path_prefix, req.include_tests)

    @app.get("/healthz")
    def healthz() -> dict:
        try:
            with state["pool"].connection(timeout=2.0) as conn:
                conn.execute("SELECT 1")
        except Exception as exc:
            log.warning("healthz check failed: %s", exc)
            raise HTTPException(503, "database unavailable") from exc
        return {"ok": True}

    @app.get("/stats")
    def stats() -> dict:
        with state["pool"].connection() as conn:
            return db.index_info(conn, settings)

    @app.post("/search")
    async def search(req: SearchRequest) -> dict:
        hits = await run_in_threadpool(_retrieve, req)
        return {"results": [h.as_dict() for h in hits]}

    @app.post("/ask")
    async def ask(req: AskRequest) -> dict:
        if not (settings.llm_base_url and settings.llm_model):
            raise HTTPException(501, "LLM_BASE_URL and LLM_MODEL are not configured; use /search instead")
        hits = await run_in_threadpool(_retrieve, req)
        if not hits:
            return {"answer": "The index returned no matching context.", "sources": []}

        context = "\n\n".join(
            f"<excerpt path=\"{h.source_path}\" chunk=\"{h.chunk_index}\">\n{h.content}\n</excerpt>"
            for h in hits
        )
        payload = {
            "model": settings.llm_model,
            "max_tokens": req.max_tokens,
            "temperature": 0.1,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {req.query}"},
            ],
        }
        client = state.get("llm_client")
        close_client = False
        if client is None:
            headers = {"Authorization": f"Bearer {settings.llm_api_key}"} if settings.llm_api_key else {}
            client = httpx.AsyncClient(base_url=settings.llm_base_url.rstrip("/"), headers=headers, timeout=120)
            close_client = True
        try:
            resp = await client.post("/chat/completions", json=payload)
        except httpx.TimeoutException as exc:
            log.warning("LLM request timed out: %s", exc)
            raise HTTPException(504, "LLM request timed out") from exc
        except httpx.HTTPError as exc:
            log.exception("LLM transport error")
            raise HTTPException(502, "LLM request failed") from exc
        finally:
            if close_client:
                await client.aclose()
        if resp.status_code >= 400:
            log.error("LLM error %s: %s", resp.status_code, resp.text[:500])
            raise HTTPException(502, "LLM request failed")
        try:
            answer = resp.json()["choices"][0]["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            log.error("unexpected LLM response: %s", resp.text[:500])
            raise HTTPException(502, "unexpected LLM response") from exc
        if answer is None:
            answer = ""
        return {"answer": answer, "sources": [{"source_path": h.source_path, "chunk_index": h.chunk_index,
                                               "score": round(h.score, 4)} for h in hits]}

    app.add_middleware(BearerAuth, tokens=settings.api_tokens,
                       allow_unauthenticated=settings.allow_unauthenticated)
    # Mounted last so the REST routes above take precedence; serves POST/GET/DELETE /mcp.
    app.mount("/", mcp_app)
    return app


app = create_app()
