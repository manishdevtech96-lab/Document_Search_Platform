"""API contract tests.

TestClient is used without its context manager so the lifespan (which needs
PostgreSQL, Ollama and Phoenix) does not run; the database dependency is overridden
with a stub instead.
"""
from __future__ import annotations

from typing import Any, Optional

import pytest
from fastapi.testclient import TestClient

from app.api.deps import require_api_key
from app.config import settings
from app.database.db import get_db
from app.main import app

API_KEY = "test-key-abc"


class StubSession:
    """Minimal stand-in for AsyncSession covering what the routes call."""

    def __init__(self, get_result: Any = None, scalars: Optional[list] = None):
        self._get_result = get_result
        self._scalars = scalars or []

    async def get(self, *_args, **_kwargs):
        return self._get_result

    async def execute(self, *_args, **_kwargs):
        rows = self._scalars

        class _Result:
            def scalars(self_inner):
                class _Scalars:
                    def all(self_s):
                        return rows

                return _Scalars()

            def scalar_one_or_none(self_inner):
                return rows[0] if rows else None

            def mappings(self_inner):
                class _M:
                    def all(self_m):
                        return []

                return _M()

        return _Result()

    async def commit(self):
        return None

    async def rollback(self):
        return None

    async def delete(self, *_args, **_kwargs):
        return None


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(settings, "AUTH_ENABLED", True, raising=False)
    monkeypatch.setattr(settings, "API_KEYS", API_KEY, raising=False)
    app.dependency_overrides[get_db] = lambda: StubSession()
    test_client = TestClient(app, raise_server_exceptions=False)
    yield test_client
    app.dependency_overrides.clear()


@pytest.fixture
def open_client():
    """Client with authentication bypassed, for shape assertions."""
    app.dependency_overrides[get_db] = lambda: StubSession()
    app.dependency_overrides[require_api_key] = lambda: "test"
    test_client = TestClient(app, raise_server_exceptions=False)
    yield test_client
    app.dependency_overrides.clear()


# ── authentication ─────────────────────────────────────────────────────────
def test_protected_route_requires_a_key(client):
    response = client.get("/api/v1/documents")
    assert response.status_code == 401
    assert response.json()["code"] == "unauthorized"


def test_wrong_key_is_rejected(client):
    response = client.get("/api/v1/documents", headers={"X-API-Key": "nope"})
    assert response.status_code == 401


def test_correct_key_is_accepted(client):
    response = client.get("/api/v1/documents", headers={"X-API-Key": API_KEY})
    assert response.status_code == 200


def test_root_is_public(open_client):
    assert open_client.get("/").status_code == 200


# ── error contract ─────────────────────────────────────────────────────────
def test_missing_document_returns_404_not_500(open_client):
    """Regression: the double-yield dependency turned every 404 into a bare 500."""
    response = open_client.get("/api/v1/documents/00000000-0000-0000-0000-000000000000")
    assert response.status_code == 404
    body = response.json()
    assert body["code"] == "document_not_found"
    assert body["request_id"]


def test_malformed_uuid_returns_422(open_client):
    response = open_client.get("/api/v1/documents/not-a-uuid")
    assert response.status_code == 422
    assert response.json()["code"] == "invalid_document_id"


def test_validation_error_has_the_standard_envelope(open_client):
    response = open_client.post("/api/v1/search", json={"top_k": 3})
    assert response.status_code == 422
    body = response.json()
    assert body["code"] == "validation_error"
    assert "errors" in body


def test_every_error_carries_a_request_id(open_client):
    response = open_client.get("/api/v1/documents/not-a-uuid")
    assert response.json()["request_id"]
    assert response.headers.get("X-Request-ID")


# ── OpenAPI completeness (a graded deliverable) ────────────────────────────
def test_openapi_documents_every_route(open_client):
    schema = open_client.get("/openapi.json").json()
    paths = schema["paths"]
    assert "/api/v1/chat" in paths
    assert "/api/v1/search" in paths
    assert "/api/v1/documents" in paths
    assert "/api/v1/ingestion" in paths
    assert "/v1/chat/completions" in paths


def test_openapi_operations_have_summaries_and_response_models(open_client):
    schema = open_client.get("/openapi.json").json()
    missing_summary, missing_schema = [], []

    for path, operations in schema["paths"].items():
        for method, operation in operations.items():
            if method not in {"get", "post", "delete", "put", "patch"}:
                continue
            if not operation.get("summary"):
                missing_summary.append(f"{method.upper()} {path}")
            ok = operation.get("responses", {}).get("200", {})
            if not ok.get("content"):
                missing_schema.append(f"{method.upper()} {path}")

    assert not missing_summary, f"operations without a summary: {missing_summary}"
    assert not missing_schema, f"operations without a 200 schema: {missing_schema}"


def test_openapi_documents_error_responses(open_client):
    schema = open_client.get("/openapi.json").json()
    chat = schema["paths"]["/api/v1/chat"]["post"]["responses"]
    for code in ("401", "422", "429", "503"):
        assert code in chat, f"error response {code} is undocumented on /api/v1/chat"


def test_openapi_declares_the_api_key_scheme(open_client):
    schema = open_client.get("/openapi.json").json()
    schemes = schema.get("components", {}).get("securitySchemes", {})
    assert any(s.get("name") == "X-API-Key" for s in schemes.values()), schemes
