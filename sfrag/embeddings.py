"""Pluggable embedders. Heavy imports are lazy so the default (LiteLLM) image needs no torch."""
from __future__ import annotations

from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import hashlib
import logging
import math
import random
import re
import threading
import time
from typing import Protocol

import httpx
import numpy as np

from .config import Settings

log = logging.getLogger("sfrag.embeddings")

BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class Embedder(Protocol):
    name: str
    dim: int

    def embed_documents(self, texts: list[str]) -> list[np.ndarray]: ...
    def embed_query(self, text: str) -> np.ndarray: ...


def _parse_retry_after(header: str | None, max_wait: float = 60.0) -> float | None:
    if not header:
        return None
    raw = header.strip()
    try:
        secs = float(raw)
        if math.isfinite(secs) and secs >= 0:
            return min(secs, max_wait)
        return None
    except ValueError:
        pass
    try:
        dt = parsedate_to_datetime(raw)
    except (TypeError, ValueError):
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    delta = (dt - datetime.now(timezone.utc)).total_seconds()
    return max(0.0, min(delta, max_wait))


class OpenAICompatibleEmbedder:
    """POST {base}/embeddings on a LiteLLM proxy (or any OpenAI-compatible server).

    LiteLLM routes the model alias to the real provider (Azure OpenAI, Bedrock, Vertex, Cohere, ...),
    so changing upstream providers is a proxy config change, not a code change here.
    """

    RETRY_STATUS = {408, 409, 429, 500, 502, 503, 504}

    def __init__(self, s: Settings, transport: httpx.BaseTransport | None = None):
        if not s.embedding_base_url:
            raise ValueError("EMBEDDING_BASE_URL is required (e.g. http://litellm.litellm.svc.cluster.local:4000)")
        self.name = s.embedding_model
        self.dim = s.embedding_dim
        self._batch = s.embedding_batch_size
        self._prefix = s.query_prefix
        self._send_dims = s.embedding_send_dimensions
        self._doc_extra = dict(s.embedding_extra_params)
        self._query_extra = {**s.embedding_extra_params, **s.embedding_query_extra_params}
        self._retries = s.embedding_max_retries
        headers = {"Authorization": f"Bearer {s.embedding_api_key}"} if s.embedding_api_key else {}
        self._client = httpx.Client(base_url=s.embedding_base_url.rstrip("/"), headers=headers,
                                    timeout=s.embedding_timeout_s, transport=transport)

    def close(self) -> None:
        self._client.close()

    def _post(self, inputs: list[str], extra: dict | None = None) -> list[np.ndarray]:
        body = {**(extra or {}), "model": self.name, "input": inputs}
        if self._send_dims:
            body["dimensions"] = self.dim
        for attempt in range(self._retries + 1):
            try:
                resp = self._client.post("/embeddings", json=body)
            except httpx.TransportError as exc:
                if attempt == self._retries:
                    raise
                wait = self._backoff(attempt)
                log.warning("embeddings request failed (%s); retrying in %.1fs", exc, wait)
                time.sleep(wait)
                continue
            if resp.status_code in self.RETRY_STATUS and attempt < self._retries:
                parsed = _parse_retry_after(resp.headers.get("retry-after"))
                wait = parsed if parsed is not None else self._backoff(attempt)
                log.warning("LiteLLM returned %s; retrying in %.1fs", resp.status_code, wait)
                time.sleep(wait)
                continue
            if resp.status_code >= 400:
                # LiteLLM puts the upstream reason in error.message; don't log the request (it holds source code).
                raise RuntimeError(f"embeddings request failed: HTTP {resp.status_code}: {resp.text[:500]}")
            try:
                data = sorted(resp.json()["data"], key=lambda d: d["index"])
            except (ValueError, KeyError, TypeError) as exc:
                raise RuntimeError(f"unexpected embeddings response: {resp.text[:500]}") from exc
            if len(data) != len(inputs):
                raise RuntimeError(f"asked for {len(inputs)} embeddings, got {len(data)}")
            out = []
            for d in data:
                v = np.asarray(d["embedding"], dtype=np.float32)
                if v.shape[0] != self.dim:
                    raise ValueError(f"model {self.name!r} returned {v.shape[0]}-d vectors but EMBEDDING_DIM={self.dim}")
                norm = float(np.linalg.norm(v))
                out.append(v / norm if norm > 0 else v)
            return out
        raise AssertionError("unreachable")

    @staticmethod
    def _backoff(attempt: int) -> float:
        return min(30.0, 2 ** attempt) * (0.5 + random.random() / 2)

    def embed_documents(self, texts: list[str]) -> list[np.ndarray]:
        out: list[np.ndarray] = []
        for i in range(0, len(texts), self._batch):
            out.extend(self._post(texts[i:i + self._batch], self._doc_extra))
        return out

    def embed_query(self, text: str) -> np.ndarray:
        return self._post([self._prefix + text], self._query_extra)[0]


class LocalEmbedder:
    """sentence-transformers on CPU. Only available in images built with INCLUDE_LOCAL_MODEL=true."""

    def __init__(self, s: Settings):
        try:
            from sentence_transformers import SentenceTransformer  # lazy
        except ImportError as exc:
            raise RuntimeError("EMBEDDING_PROVIDER=local needs an image built with INCLUDE_LOCAL_MODEL=true") from exc

        self.name = s.embedding_model
        self._model = SentenceTransformer(s.embedding_model, device="cpu")
        self.dim = self._model.get_sentence_embedding_dimension()
        if self.dim != s.embedding_dim:
            raise ValueError(f"{s.embedding_model} produces {self.dim}-d vectors but EMBEDDING_DIM={s.embedding_dim}")
        self._batch = s.embedding_batch_size
        self._prefix = s.query_prefix or (BGE_QUERY_PREFIX if "bge" in s.embedding_model.lower() else "")
        self._lock = threading.Lock()

    def embed_documents(self, texts: list[str]) -> list[np.ndarray]:
        if not texts:
            return []
        with self._lock:
            vecs = self._model.encode(texts, batch_size=self._batch, normalize_embeddings=True,
                                      convert_to_numpy=True, show_progress_bar=False)
        return list(vecs.astype(np.float32))

    def embed_query(self, text: str) -> np.ndarray:
        with self._lock:
            vec = self._model.encode([self._prefix + text], normalize_embeddings=True,
                                     convert_to_numpy=True, show_progress_bar=False)[0]
        return vec.astype(np.float32)


class FakeEmbedder:
    """Deterministic hashed bag-of-words. For tests and local smoke runs only."""

    _TOKEN = re.compile(r"[A-Za-z_][A-Za-z0-9_]+")

    def __init__(self, s: Settings):
        self.name = "fake-hash"
        self.dim = s.embedding_dim

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        for tok in self._TOKEN.findall(text.lower()):
            h = int.from_bytes(hashlib.blake2b(tok.encode(), digest_size=8).digest(), "little")
            v[h % self.dim] += 1.0 if (h >> 63) == 0 else -1.0
        n = math.sqrt(float(v @ v))
        return v / n if n else v

    def embed_documents(self, texts: list[str]) -> list[np.ndarray]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> np.ndarray:
        return self._vec(text)


def build_embedder(s: Settings) -> Embedder:
    provider = s.embedding_provider.lower()
    if provider in {"litellm", "openai"}:
        return OpenAICompatibleEmbedder(s)
    if provider == "local":
        return LocalEmbedder(s)
    if provider == "fake":
        return FakeEmbedder(s)
    raise ValueError(f"Unknown EMBEDDING_PROVIDER {s.embedding_provider!r}")
