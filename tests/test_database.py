"""Regression tests for the session dependency.

The original ``get_db`` yielded a second time from its exception handler. A FastAPI
dependency generator must yield exactly once; yielding again raises
``RuntimeError: generator didn't stop after athrow()``, which replaces the original
exception and turned every 404 in the API into a bare 500.
"""
from __future__ import annotations

import inspect

import pytest
from fastapi import Depends, FastAPI, HTTPException
from fastapi.testclient import TestClient

from app.database import db as db_module


def test_get_db_yields_exactly_once():
    import ast
    import textwrap

    tree = ast.parse(textwrap.dedent(inspect.getsource(db_module.get_db)))
    yields = [n for n in ast.walk(tree) if isinstance(n, (ast.Yield, ast.YieldFrom))]
    assert len(yields) == 1, (
        f"get_db must yield exactly once, found {len(yields)}; "
        "a second yield swallows every HTTP error raised by a route."
    )


@pytest.mark.parametrize("status_code", [400, 404, 422])
def test_http_errors_survive_a_single_yield_dependency(status_code):
    async def dependency():
        # Same control flow as app.database.db.get_db.
        try:
            yield "session"
        except Exception:
            raise

    app = FastAPI()

    @app.get("/boom")
    async def boom(_=Depends(dependency)):
        raise HTTPException(status_code=status_code, detail="expected")

    client = TestClient(app, raise_server_exceptions=False)
    response = client.get("/boom")
    assert response.status_code == status_code
    assert response.json()["detail"] == "expected"


def test_double_yield_dependency_is_the_bug_we_fixed():
    """Demonstrates the original failure mode so it cannot quietly return."""

    async def buggy_dependency():
        try:
            yield "session"
        except Exception:
            yield None  # the bug

    app = FastAPI()

    @app.get("/boom")
    async def boom(_=Depends(buggy_dependency)):
        raise HTTPException(status_code=404, detail="expected")

    client = TestClient(app, raise_server_exceptions=False)
    assert client.get("/boom").status_code == 500
