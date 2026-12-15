"""MCP (Model Context Protocol) tools over the RAG index, served at /mcp by the API.

Devin (Desktop, CLI, and the cloud agent) connects to this as a remote Streamable HTTP MCP server.
The tools return raw retrieved context; Devin's own model does the reasoning.
"""
from __future__ import annotations

import logging
import re
from typing import Annotated

import anyio
import httpx
import psycopg
from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations
from pydantic import Field

from . import db
from .config import Settings

log = logging.getLogger("sfrag.mcp")

INSTRUCTIONS = """\
Semantic search over the team's Salesforce Sales Cloud repository: Apex classes and triggers, LWC/Aura components,
object/field/validation-rule/record-type metadata, flows, permission sets, custom metadata and docs.

Use search_salesforce_code before changing Apex, triggers, flows or fields to find existing implementations,
callers, related metadata and conventions, especially code outside the files you have open.
Use list_salesforce_metadata for exact listings (e.g. every field on an object, every flow whose name contains X).
Results reflect the default branch at the commit shown in each response; for files you are editing locally,
your working copy is authoritative.
"""

KINDS = ("apex_class, apex_trigger, apex, soql, lwc, aura, object, field, validationRule, recordType, flow, "
         "customMetadata, permissionset, namedCredential, doc")


def _fence_lang(source_path: str, kind: str | None, content: str) -> str:
    if source_path.endswith(".html"):
        return "html"
    if source_path.endswith(".cmp"):
        return "xml"
    if source_path.endswith(".js"):
        return "javascript"
    if source_path.endswith("-meta.xml"):
        return "xml" if content.lstrip().startswith("<") else "yaml"
    if kind in {"apex_class", "apex_trigger", "apex"}:
        return "apex"
    if kind == "soql":
        return "sql"
    if kind == "doc":
        return "markdown"
    return ""


def _fence(content: str) -> str:
    longest = max((len(m.group(0)) for m in re.finditer(r"`+", content)), default=0)
    return "`" * max(3, longest + 1)


def build_mcp_server(settings: Settings, state: dict) -> MCPServer:
    """`state` is filled by the API lifespan with 'embedder' and 'pool'."""
    mcp = MCPServer(name="salescloud-rag", title="Sales Cloud codebase search", instructions=INSTRUCTIONS)
    read_only = ToolAnnotations(read_only_hint=True, destructive_hint=False, idempotent_hint=True,
                                open_world_hint=False)

    def _header(conn) -> str:
        info = db.index_info(conn, settings)
        sha = (info.get("last_indexed_sha") or "unknown")[:10]
        return f"Index: default branch @ {sha} ({info['files']} files, {info['chunks']} chunks)"

    def _search(query, k, kinds, path_prefix, include_tests) -> str:
        vec = state["embedder"].embed_query(query)
        with state["pool"].connection() as conn:
            hits = db.search(conn, settings, vec, k, kinds or None, path_prefix or None, include_tests)
            header = _header(conn)
        if not hits:
            return f"{header}\n\nNo results. Try different wording, or drop the kinds/path_prefix filters."
        parts = [header]
        for i, h in enumerate(hits, 1):
            lang = _fence_lang(h.source_path, h.metadata.get("kind"), h.content)
            fence = _fence(h.content)
            parts.append(
                f"### {i}. {h.source_path}  (score {h.score:.3f}, kind {h.metadata.get('kind')}, "
                f"chunk {h.chunk_index + 1}/{h.metadata.get('chunks', '?')})\n{fence}{lang}\n{h.content}\n{fence}")
        return "\n\n".join(parts)

    @mcp.tool(title="Search Salesforce code", annotations=read_only)
    async def search_salesforce_code(
        query: Annotated[str, Field(min_length=1, max_length=4000,
                                    description="Natural-language question or code-ish phrase, e.g. "
                                                "'where is broker commission rate applied on Opportunity close'")],
        k: Annotated[int, Field(ge=1, le=25, description="Number of chunks to return")] = 8,
        kinds: Annotated[list[str] | None, Field(description=f"Optional filter. Values: {KINDS}")] = None,
        path_prefix: Annotated[str | None, Field(description="Optional repo path prefix, "
                                                             "e.g. force-app/main/default/classes/")] = None,
        include_tests: Annotated[bool, Field(description="Include Apex test classes")] = False,
    ) -> str:
        """Semantic search across the Sales Cloud repo. Returns the most relevant code/metadata chunks with paths."""
        try:
            return await anyio.to_thread.run_sync(_search, query, k, kinds, path_prefix, include_tests)
        except db.IndexNotReady as exc:
            return str(exc)
        except (httpx.HTTPError, psycopg.Error, RuntimeError):
            log.exception("search_salesforce_code failed")
            return "Search failed due to a backend error; please retry shortly."

    def _list(kind, sobject, name_contains, limit) -> str:
        with state["pool"].connection() as conn:
            rows = db.list_metadata(conn, settings, kind, sobject, name_contains, limit)
            header = _header(conn)
        if not rows:
            return f"{header}\n\nNothing matched."
        lines = [header, ""]
        for r in rows:
            extras = ", ".join(f"{k}={r[k]}" for k in ("sobject", "type", "label") if r.get(k))
            lines.append(f"- {r['name']} [{r['kind']}] {r['path']}" + (f" ({extras})" if extras else ""))
            if r.get("description"):
                lines.append(f"    {r['description']}")
        if len(rows) == limit:
            lines.append(f"\n(limited to {limit}; narrow the filters or raise limit)")
        return "\n".join(lines)

    @mcp.tool(title="List Salesforce metadata", annotations=read_only)
    async def list_salesforce_metadata(
        kind: Annotated[str | None, Field(description=f"Component kind. Values: {KINDS}")] = None,
        sobject: Annotated[str | None, Field(description="Object API name, e.g. Broker__c or Opportunity")] = None,
        name_contains: Annotated[str | None, Field(description="Substring of the API/component name")] = None,
        limit: Annotated[int, Field(ge=1, le=500)] = 100,
    ) -> str:
        """Exact listing of indexed components by kind/object/name (not semantic). E.g. all fields on Broker__c."""
        try:
            return await anyio.to_thread.run_sync(_list, kind, sobject, name_contains, limit)
        except db.IndexNotReady as exc:
            return str(exc)
        except (httpx.HTTPError, psycopg.Error, RuntimeError):
            log.exception("list_salesforce_metadata failed")
            return "Metadata listing failed due to a backend error; please retry shortly."

    return mcp
