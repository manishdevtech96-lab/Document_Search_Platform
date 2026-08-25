"""Shared fixtures.

Unit tests never touch PostgreSQL, Ollama or Phoenix. Tests that do are marked
``integration`` and skipped unless RUN_INTEGRATION=1.
"""
from __future__ import annotations

import os
from typing import Any, Dict, List

import pytest


def pytest_collection_modifyitems(config, items):
    if os.getenv("RUN_INTEGRATION") == "1":
        return
    skip = pytest.mark.skip(reason="integration test; set RUN_INTEGRATION=1 to run")
    for item in items:
        if "integration" in item.keywords:
            item.add_marker(skip)


@pytest.fixture
def chunks() -> List[Dict[str, Any]]:
    return [
        {
            "node_id": "n1",
            "document_id": "11111111-1111-1111-1111-111111111111",
            "filename": "leave_policy.pdf",
            "page_number": 2,
            "section": "Annual Leave",
            "content": "Full-time employees receive 20 days of paid annual leave. "
                       "Contact hr@acme.example.com or call 555-123-4567.",
            "score": 0.81,
        },
        {
            "node_id": "n2",
            "document_id": "11111111-1111-1111-1111-111111111111",
            "filename": "leave_policy.pdf",
            "page_number": 5,
            "section": "Sick Leave",
            "content": "Ten days of paid sick leave are provided each year.",
            "score": 0.62,
        },
    ]


@pytest.fixture
def parsed_pdf() -> Dict[str, Any]:
    """Elements shaped the way DoclingParser emits them, with normalised labels."""
    return {
        "filename": "handbook.pdf",
        "content": "...",
        "parser": "docling",
        "total_pages": 2,
        "elements": [
            {"text": "Annual Leave", "label": "section_header", "page": 1},
            {"text": "Employees receive twenty days each year.", "label": "text", "page": 1},
            {"text": "Sick Leave", "label": "section_header", "page": 2},
            {"text": "Ten days are provided annually.", "label": "text", "page": 2},
        ],
    }
