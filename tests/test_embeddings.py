from datetime import datetime, timedelta, timezone
from email.utils import format_datetime
import json

import httpx
import numpy as np
import pytest

from sfrag.config import Settings
from sfrag.embeddings import OpenAICompatibleEmbedder, _parse_retry_after, build_embedder


def settings(**kw) -> Settings:
    s = Settings()
    s.embedding_base_url = "http://litellm:4000"
    s.embedding_api_key = "sk-test"
    s.embedding_model = "sfrag-embed"
    s.embedding_dim = 4
    s.embedding_batch_size = 2
    s.embedding_max_retries = 2
    s.embedding_extra_params = {}
    s.query_prefix = ""
    for k, v in kw.items():
        setattr(s, k, v)
    return s


class FakeLiteLLM:
    def __init__(self, fail_first: int = 0, dim: int = 4):
        self.calls: list[dict] = []
        self.headers: list[httpx.Headers] = []
        self.fail_first = fail_first
        self.dim = dim

    def __call__(self, request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/embeddings"
        body = json.loads(request.content)
        self.calls.append(body)
        self.headers.append(request.headers)
        if self.fail_first:
            self.fail_first -= 1
            return httpx.Response(429, headers={"retry-after": "0"}, json={"error": {"message": "rate limited"}})
        data = [{"index": i, "embedding": [float(i + 1)] * self.dim, "object": "embedding"}
                for i in range(len(body["input"]))][::-1]  # out of order on purpose
        return httpx.Response(200, json={"data": data, "model": body["model"]})


def test_batches_order_auth_and_normalization():
    server = FakeLiteLLM()
    emb = OpenAICompatibleEmbedder(settings(), transport=httpx.MockTransport(server))
    vecs = emb.embed_documents(["a", "b", "c"])
    assert [len(c["input"]) for c in server.calls] == [2, 1]
    assert server.calls[0]["model"] == "sfrag-embed" and "dimensions" not in server.calls[0]
    assert server.headers[0]["authorization"] == "Bearer sk-test"
    assert all(np.isclose(np.linalg.norm(v), 1.0) for v in vecs)


def test_dimensions_extra_params_and_query_prefix():
    server = FakeLiteLLM()
    s = settings(embedding_send_dimensions=True, query_prefix="q: ",
                 embedding_extra_params={"input_type": "search_query", "metadata": {"tags": ["sfrag"]}})
    OpenAICompatibleEmbedder(s, transport=httpx.MockTransport(server)).embed_query("hello")
    call = server.calls[0]
    assert call["dimensions"] == 4 and call["input"] == ["q: hello"]
    assert call["input_type"] == "search_query" and call["metadata"] == {"tags": ["sfrag"]}


def test_retries_on_429(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda _: None)
    server = FakeLiteLLM(fail_first=2)
    emb = OpenAICompatibleEmbedder(settings(), transport=httpx.MockTransport(server))
    assert len(emb.embed_documents(["a"])) == 1
    assert len(server.calls) == 3


def test_gives_up_after_max_retries(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda _: None)
    emb = OpenAICompatibleEmbedder(settings(), transport=httpx.MockTransport(FakeLiteLLM(fail_first=10)))
    with pytest.raises(RuntimeError, match="429"):
        emb.embed_documents(["a"])


def test_dimension_mismatch_is_loud():
    emb = OpenAICompatibleEmbedder(settings(), transport=httpx.MockTransport(FakeLiteLLM(dim=8)))
    with pytest.raises(ValueError, match="EMBEDDING_DIM"):
        emb.embed_documents(["a"])


def test_litellm_is_default_provider(monkeypatch):
    monkeypatch.delenv("EMBEDDING_PROVIDER", raising=False)
    assert isinstance(build_embedder(settings()), OpenAICompatibleEmbedder)


def test_query_extra_params_and_model_override_protection():
    server = FakeLiteLLM()
    s = settings(
        embedding_extra_params={"input_type": "search_document", "model": "evil", "input": ["bad"]},
        embedding_query_extra_params={"input_type": "search_query"},
    )
    emb = OpenAICompatibleEmbedder(s, transport=httpx.MockTransport(server))
    emb.embed_documents(["doc text"])
    emb.embed_query("query text")
    assert server.calls[0]["input_type"] == "search_document"
    assert server.calls[0]["model"] == "sfrag-embed" and server.calls[0]["input"] == ["doc text"]
    assert server.calls[1]["input_type"] == "search_query"
    assert server.calls[1]["model"] == "sfrag-embed" and server.calls[1]["input"] == ["query text"]


def test_parse_retry_after():
    assert _parse_retry_after("1.5") == 1.5
    assert _parse_retry_after("3600", max_wait=60.0) == 60.0
    assert _parse_retry_after("-5") is None
    assert _parse_retry_after("not-a-date") is None
    future = format_datetime(datetime.now(timezone.utc) + timedelta(seconds=10), usegmt=True)
    parsed = _parse_retry_after(future, max_wait=60.0)
    assert parsed is not None and 5.0 <= parsed <= 11.0
    far_future = format_datetime(datetime.now(timezone.utc) + timedelta(hours=2), usegmt=True)
    assert _parse_retry_after(far_future, max_wait=60.0) == 60.0
