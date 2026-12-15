"""Runtime configuration, read from environment variables.

Database connection uses the standard libpq variables (PGHOST, PGPORT,
PGDATABASE, PGUSER, PGPASSWORD, PGSSLMODE), so nothing DB-specific lives here.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field


def _env_list(name: str, default: list[str]) -> list[str]:
    raw = os.getenv(name)
    if not raw:
        return default
    return [p.strip() for p in raw.split(",") if p.strip()]


def _env_json(name: str) -> dict:
    raw = os.getenv(name, "").strip()
    if not raw:
        return {}
    try:
        return json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{name} is not valid JSON: {exc}") from exc


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


DEFAULT_INCLUDE = [
    "**/*.cls",
    "**/*.trigger",
    "**/*.apex",
    "**/*.soql",
    "**/lwc/**/*.js",
    "**/lwc/**/*.html",
    "**/aura/**/*.cmp",
    "**/aura/**/*.js",
    "**/*.object-meta.xml",
    "**/*.field-meta.xml",
    "**/*.validationRule-meta.xml",
    "**/*.recordType-meta.xml",
    "**/*.flow-meta.xml",
    "**/*.customMetadata-meta.xml",
    "**/*.permissionset-meta.xml",
    "**/*.namedCredential-meta.xml",
    "**/*.md",
]

DEFAULT_EXCLUDE = [
    "**/node_modules/**",
    "**/.sfdx/**",
    "**/.sf/**",
    "**/.git/**",
    "rag/**",
    "**/profiles/**",
    "**/translations/**",
    "**/objectTranslations/**",
    "**/staticresources/**",
    "**/CHANGELOG.md",
]


@dataclass
class Settings:
    # Where the Salesforce repo is checked out (the k8s Job clones it here).
    repo_dir: str = field(default_factory=lambda: os.getenv("REPO_DIR", "/workspace/repo"))
    git_sha: str | None = field(default_factory=lambda: os.getenv("GIT_SHA"))
    git_sha_file: str = field(default_factory=lambda: os.getenv("GIT_SHA_FILE", "/workspace/sha"))

    include: list[str] = field(default_factory=lambda: _env_list("INCLUDE_GLOBS", DEFAULT_INCLUDE))
    exclude: list[str] = field(default_factory=lambda: _env_list("EXCLUDE_GLOBS", DEFAULT_EXCLUDE))
    max_file_bytes: int = field(default_factory=lambda: int(os.getenv("MAX_FILE_BYTES", "1000000")))

    # Chunking (characters, not tokens; ~1500 chars of Apex fits a 512-token model).
    chunk_max_chars: int = field(default_factory=lambda: int(os.getenv("CHUNK_MAX_CHARS", "1500")))
    chunk_overlap_chars: int = field(default_factory=lambda: int(os.getenv("CHUNK_OVERLAP_CHARS", "200")))

    # Embeddings: litellm (default) | openai | local | fake
    #   litellm/openai -> POST {EMBEDDING_BASE_URL}/embeddings (OpenAI-compatible)
    #   local          -> sentence-transformers in-process (image built with INCLUDE_LOCAL_MODEL=true)
    embedding_provider: str = field(default_factory=lambda: os.getenv("EMBEDDING_PROVIDER", "litellm"))
    # For LiteLLM this is the `model_name` alias from the proxy's config.yaml, not the upstream model id.
    embedding_model: str = field(default_factory=lambda: os.getenv("EMBEDDING_MODEL", "text-embedding-3-small"))
    embedding_dim: int = field(default_factory=lambda: int(os.getenv("EMBEDDING_DIM", "1536")))
    embedding_batch_size: int = field(default_factory=lambda: int(os.getenv("EMBEDDING_BATCH_SIZE", "64")))
    # Prepended to search queries only. bge models want an instruction; OpenAI-style models want none.
    query_prefix: str = field(default_factory=lambda: os.getenv("EMBEDDING_QUERY_PREFIX", ""))
    embedding_base_url: str = field(
        default_factory=lambda: os.getenv("EMBEDDING_BASE_URL", "http://litellm.litellm.svc.cluster.local:4000"))
    # A LiteLLM virtual key (sk-...). Scope it to the embedding model and give it a budget.
    embedding_api_key: str = field(default_factory=lambda: os.getenv("EMBEDDING_API_KEY", ""))
    # Send `dimensions` in the request (text-embedding-3-* can shorten vectors; most other models reject it).
    embedding_send_dimensions: bool = field(default_factory=lambda: _env_bool("EMBEDDING_SEND_DIMENSIONS"))
    # Extra JSON merged into every embeddings request, e.g. {"input_type": "search_document"} for Cohere,
    # or {"metadata": {"tags": ["sfrag"]}} for LiteLLM spend tracking.
    embedding_extra_params: dict = field(default_factory=lambda: _env_json("EMBEDDING_EXTRA_PARAMS"))
    # Extra JSON merged on top of embedding_extra_params for search queries only (e.g. {"input_type": "search_query"}).
    embedding_query_extra_params: dict = field(default_factory=lambda: _env_json("EMBEDDING_QUERY_EXTRA_PARAMS"))
    embedding_timeout_s: float = field(default_factory=lambda: float(os.getenv("EMBEDDING_TIMEOUT_S", "60")))
    embedding_max_retries: int = field(default_factory=lambda: int(os.getenv("EMBEDDING_MAX_RETRIES", "5")))

    # Storage
    table_prefix: str = field(default_factory=lambda: os.getenv("TABLE_PREFIX", "sfrag"))
    reindex: bool = field(default_factory=lambda: _env_bool("REINDEX"))
    hnsw_ef_search: int = field(default_factory=lambda: int(os.getenv("HNSW_EF_SEARCH", "100")))

    # API auth
    api_tokens: list[str] = field(default_factory=lambda: _env_list("API_TOKENS", []))
    allow_unauthenticated: bool = field(default_factory=lambda: _env_bool("ALLOW_UNAUTHENTICATED"))

    # Generation for /ask (any OpenAI-compatible /v1/chat/completions endpoint).
    llm_base_url: str = field(default_factory=lambda: os.getenv("LLM_BASE_URL", ""))
    llm_api_key: str = field(default_factory=lambda: os.getenv("LLM_API_KEY", ""))
    llm_model: str = field(default_factory=lambda: os.getenv("LLM_MODEL", ""))

    def __post_init__(self) -> None:
        if not re.fullmatch(r"[a-z_][a-z0-9_]{0,35}", self.table_prefix):
            raise ValueError(f"TABLE_PREFIX must be a simple lowercase identifier (<=36 chars), got {self.table_prefix!r}")
        if not isinstance(self.embedding_extra_params, dict):
            raise ValueError("EMBEDDING_EXTRA_PARAMS must be a JSON object")
        if not isinstance(self.embedding_query_extra_params, dict):
            raise ValueError("EMBEDDING_QUERY_EXTRA_PARAMS must be a JSON object")
        if self.max_file_bytes <= 0:
            raise ValueError("MAX_FILE_BYTES must be positive")
        if self.chunk_max_chars <= 0:
            raise ValueError("CHUNK_MAX_CHARS must be positive")
        if self.chunk_overlap_chars < 0:
            raise ValueError("CHUNK_OVERLAP_CHARS must be non-negative")
        if self.chunk_overlap_chars >= self.chunk_max_chars:
            raise ValueError("CHUNK_OVERLAP_CHARS must be smaller than CHUNK_MAX_CHARS")
        if self.embedding_dim <= 0:
            raise ValueError("EMBEDDING_DIM must be positive")
        if self.embedding_batch_size < 1:
            raise ValueError("EMBEDDING_BATCH_SIZE must be at least 1")
        if self.embedding_timeout_s <= 0:
            raise ValueError("EMBEDDING_TIMEOUT_S must be positive")
        if self.embedding_max_retries < 0:
            raise ValueError("EMBEDDING_MAX_RETRIES must be non-negative")
        if not (1 <= self.hnsw_ef_search <= 1000):
            raise ValueError("HNSW_EF_SEARCH must be between 1 and 1000")

    def resolved_git_sha(self) -> str | None:
        if self.git_sha:
            return self.git_sha
        try:
            with open(self.git_sha_file, encoding="utf-8") as fh:
                return fh.read().strip() or None
        except OSError:
            return None
