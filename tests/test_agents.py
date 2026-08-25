"""Agent behaviour: evidence gating, tool permissions, harness controls."""
from __future__ import annotations

import asyncio

import pytest

from app.agents.validation_agent import ValidationAgent
from app.harness.policies import ExecutionPolicy, ToolPermissionDenied
from app.harness.retry import RetryController
from app.harness.timeout import StepTimeoutError, TimeoutController


# ── evidence gate ──────────────────────────────────────────────────────────
@pytest.mark.asyncio
async def test_validation_accepts_semantic_matches_without_shared_words(chunks):
    """'PTO entitlement' shares no words with the chunk, but the vector score is high.

    The old keyword gate refused questions like this even though the corpus answered
    them.
    """
    result = await ValidationAgent().validate_evidence("What is the PTO entitlement?", chunks)
    assert result.is_valid
    assert result.chunks


@pytest.mark.asyncio
async def test_validation_rejects_low_scoring_evidence(chunks):
    weak = [dict(c, score=0.10) for c in chunks]
    result = await ValidationAgent().validate_evidence("unrelated topic", weak)
    assert not result.is_valid
    assert result.chunks == []
    assert "threshold" in result.reason.lower()


@pytest.mark.asyncio
async def test_validation_rejects_empty_retrieval():
    result = await ValidationAgent().validate_evidence("anything", [])
    assert not result.is_valid


@pytest.mark.asyncio
async def test_validation_threshold_is_configurable(chunks):
    result = await ValidationAgent().validate_evidence("q", chunks, min_score=0.99)
    assert not result.is_valid


# ── tool permissions ───────────────────────────────────────────────────────
def test_retrieval_agent_may_search():
    assert ExecutionPolicy.validate_tool_permission("Retrieval Agent", "document_vector_search")


def test_other_agents_may_not_search():
    assert not ExecutionPolicy.validate_tool_permission("Answer Agent", "document_vector_search")


def test_policy_enforcement_raises():
    ExecutionPolicy.enforce("Retrieval Agent", "document_vector_search")
    with pytest.raises(ToolPermissionDenied):
        ExecutionPolicy.enforce("Answer Agent", "document_vector_search")
    with pytest.raises(ToolPermissionDenied):
        ExecutionPolicy.enforce("Retrieval Agent", "drop_table")


# ── harness ────────────────────────────────────────────────────────────────
@pytest.mark.asyncio
async def test_retry_succeeds_after_transient_failures():
    attempts = {"n": 0}

    async def flaky():
        attempts["n"] += 1
        if attempts["n"] < 3:
            raise ConnectionError("transient")
        return "ok"

    assert await RetryController(max_retries=3, base_delay=0.01).execute_with_retry(flaky) == "ok"
    assert attempts["n"] == 3


@pytest.mark.asyncio
async def test_retry_reraises_after_exhaustion():
    async def always_fails():
        raise ConnectionError("permanent")

    with pytest.raises(ConnectionError):
        await RetryController(max_retries=1, base_delay=0.01).execute_with_retry(always_fails)


@pytest.mark.asyncio
async def test_timeout_controller_enforces_the_budget():
    async def slow():
        await asyncio.sleep(5)

    with pytest.raises(StepTimeoutError):
        await TimeoutController.run_with_timeout(slow, timeout_seconds=0.05, label="slow")


@pytest.mark.asyncio
async def test_harness_is_wired_into_the_pipeline():
    """The harness used to exist but was never called from any request path."""
    import inspect

    from app.agents.orchestration import DeterministicRAGEngine

    source = inspect.getsource(DeterministicRAGEngine)
    assert "self.harness.run_step" in source
