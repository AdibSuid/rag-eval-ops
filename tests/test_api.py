"""API integration tests: real FastAPI app + real pipeline, offline providers."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from rag_eval_ops.main import create_app
from tests.conftest import make_settings


@pytest.fixture
def client(tmp_path):
    app = create_app(make_settings(tmp_path))
    with TestClient(app) as c:
        yield c


def test_health_reports_ok_after_auto_ingest(client: TestClient) -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["indexed_chunks"] > 20
    assert body["components"]["index_sync"] == "ok"
    assert body["components"]["embedder"].startswith("hashing")


def test_ingest_inline_documents(client: TestClient) -> None:
    resp = client.post(
        "/ingest",
        json={"documents": [{"source": "notes.md", "content": "# Notes\n\nCache TTL is 1 hour."}]},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["documents"] == 1 and body["chunks"] == 1
    assert client.get("/health").json()["indexed_chunks"] == 1


def test_ingest_rejects_paths_outside_corpus(client: TestClient) -> None:
    resp = client.post("/ingest", json={"paths": ["../../pyproject.toml"]})
    assert resp.status_code == 400
    assert client.post("/ingest", json={"paths": ["nope.md"]}).status_code == 404


def test_ingest_validates_request_schema(client: TestClient) -> None:
    assert client.post("/ingest", json={"unexpected": True}).status_code == 422


def test_health_is_503_when_index_empty(tmp_path) -> None:
    app = create_app(make_settings(tmp_path, auto_ingest_on_startup=False))
    with TestClient(app) as c:
        resp = c.get("/health")
        assert resp.status_code == 503
        assert resp.json()["status"] == "degraded"
        assert resp.json()["components"]["bm25"] == "empty"
