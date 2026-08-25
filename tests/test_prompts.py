"""Prompts are configuration, not decoration.

The previous implementation loaded the YAML files and read only ``name``; the real
prompt text was hardcoded, so editing a prompt file changed nothing.
"""
from __future__ import annotations

import pytest

from app.prompts.registry import AgentPrompt, PromptError, PromptRegistry

AGENTS = ["query_agent", "retrieval_agent", "validation_agent", "answer_agent"]


@pytest.fixture
def registry() -> PromptRegistry:
    return PromptRegistry()


@pytest.mark.parametrize("key", AGENTS)
def test_every_agent_prompt_loads_and_is_complete(registry, key):
    prompt = registry.get(key)
    assert prompt.role and prompt.goal and prompt.backstory
    assert prompt.task_description and prompt.expected_output
    assert prompt.version >= 1


def test_missing_prompt_raises_rather_than_falling_back(registry):
    with pytest.raises(PromptError):
        registry.get("does_not_exist")


def test_prompt_body_reaches_the_rendered_output(tmp_path):
    """Editing the file must change what the agent is told."""
    (tmp_path / "answer_agent.yaml").write_text(
        "name: Answer Agent\n"
        "version: 9\n"
        "role: Test Role\n"
        "goal: Test Goal\n"
        "backstory: Test Backstory\n"
        "system_prompt: |\n"
        "  UNIQUE_SENTINEL_SYSTEM\n"
        "task_description: |\n"
        "  Question: $question\n"
        "  Context: $context\n"
        "expected_output: Test output\n",
        encoding="utf-8",
    )
    registry = PromptRegistry(tmp_path)
    prompt = registry.get("answer_agent")

    assert "UNIQUE_SENTINEL_SYSTEM" in prompt.render_system()
    rendered = prompt.render_task(question="Q1", context="C1")
    assert "Q1" in rendered and "C1" in rendered
    assert prompt.label == "answer_agent:v9"


def test_edits_are_picked_up_without_a_restart(tmp_path):
    path = tmp_path / "query_agent.yaml"
    base = (
        "name: Query Agent\nversion: {v}\nrole: R\ngoal: G\nbackstory: B\n"
        "system_prompt: |\n  {body}\ntask_description: |\n  $question\nexpected_output: out\n"
    )
    path.write_text(base.format(v=1, body="FIRST_VERSION"), encoding="utf-8")

    registry = PromptRegistry(tmp_path)
    assert "FIRST_VERSION" in registry.get("query_agent").render_system()

    import os, time
    path.write_text(base.format(v=2, body="SECOND_VERSION"), encoding="utf-8")
    os.utime(path, (time.time() + 1, time.time() + 1))

    reloaded = registry.get("query_agent")
    assert "SECOND_VERSION" in reloaded.render_system()
    assert reloaded.version == 2


def test_placeholders_tolerate_literal_braces():
    prompt = AgentPrompt(
        key="k", name="n", role="r", goal="g", backstory="b",
        task_description='Return JSON like {"a": 1} for $question',
    )
    rendered = prompt.render_task(question="Q")
    assert '{"a": 1}' in rendered
    assert "Q" in rendered


def test_incomplete_prompt_is_rejected(tmp_path):
    (tmp_path / "broken.yaml").write_text("name: Broken\n", encoding="utf-8")
    with pytest.raises(PromptError):
        PromptRegistry(tmp_path).get("broken")
