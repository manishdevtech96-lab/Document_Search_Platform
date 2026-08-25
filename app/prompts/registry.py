"""Externalised prompt management.

Prompts live in YAML under ``PROMPTS_DIR`` and are the single source of truth for
agent identity and instructions: nothing in the application hardcodes prompt text.
Files are re-read when their mtime changes, so a prompt can be edited and take
effect without restarting the service.

Placeholders use ``$name`` / ``${name}`` (``string.Template``) rather than
``str.format`` so that prompt bodies may contain literal braces (JSON examples,
code snippets) without escaping.
"""
from __future__ import annotations

import logging
import threading
from pathlib import Path
from string import Template
from typing import Any, Dict, List

import yaml
from pydantic import BaseModel, Field, ValidationError

from app.config import settings

logger = logging.getLogger(__name__)


class PromptError(RuntimeError):
    """Raised when a prompt file is missing, unreadable or incomplete."""


class AgentPrompt(BaseModel):
    """One agent's externally managed configuration."""

    key: str
    name: str
    version: int = 1
    #: CrewAI agent identity.
    role: str
    goal: str
    backstory: str
    #: Used by the deterministic engine and as the agent's grounding rules.
    system_prompt: str = ""
    #: CrewAI task definition.
    task_description: str = ""
    expected_output: str = ""
    allow_delegation: bool = False
    max_iter: int = Field(default=3, ge=1, le=25)

    def render(self, field: str, **variables: Any) -> str:
        raw = getattr(self, field, "") or ""
        return Template(raw).safe_substitute(**variables).strip()

    def render_system(self, **variables: Any) -> str:
        return self.render("system_prompt", **variables)

    def render_task(self, **variables: Any) -> str:
        return self.render("task_description", **variables)

    @property
    def label(self) -> str:
        """Stable identifier recorded on trace spans, e.g. ``answer_agent:v3``."""
        return f"{self.key}:v{self.version}"


class PromptRegistry:
    """Loads and caches :class:`AgentPrompt` objects from a directory of YAML files."""

    def __init__(self, directory: Path | None = None) -> None:
        self._dir = Path(directory) if directory else settings.prompts_path
        self._cache: Dict[str, AgentPrompt] = {}
        self._mtimes: Dict[str, float] = {}
        self._lock = threading.RLock()

    @property
    def directory(self) -> Path:
        return self._dir

    def _path_for(self, key: str) -> Path:
        return self._dir / f"{key}.yaml"

    def get(self, key: str) -> AgentPrompt:
        path = self._path_for(key)
        if not path.is_file():
            raise PromptError(
                f"Prompt '{key}' not found at {path}. Prompts are required configuration; "
                f"the application does not fall back to hardcoded text."
            )
        mtime = path.stat().st_mtime
        with self._lock:
            if self._cache.get(key) is not None and self._mtimes.get(key) == mtime:
                return self._cache[key]
            prompt = self._load(key, path)
            self._cache[key] = prompt
            self._mtimes[key] = mtime
            logger.info("Loaded prompt %s from %s", prompt.label, path.name)
            return prompt

    def _load(self, key: str, path: Path) -> AgentPrompt:
        try:
            data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        except yaml.YAMLError as exc:
            raise PromptError(f"Prompt '{key}' is not valid YAML: {exc}") from exc
        if not isinstance(data, dict):
            raise PromptError(f"Prompt '{key}' must be a YAML mapping.")
        data["key"] = key
        try:
            return AgentPrompt(**data)
        except ValidationError as exc:
            raise PromptError(f"Prompt '{key}' is incomplete: {exc}") from exc

    def keys(self) -> List[str]:
        return sorted(p.stem for p in self._dir.glob("*.yaml"))

    def all(self) -> Dict[str, AgentPrompt]:
        return {key: self.get(key) for key in self.keys()}

    def validate_all(self) -> List[AgentPrompt]:
        """Load every prompt so misconfiguration surfaces at startup, not mid-request."""
        prompts = list(self.all().values())
        if not prompts:
            raise PromptError(f"No prompt files found in {self._dir}.")
        return prompts

    def clear(self) -> None:
        with self._lock:
            self._cache.clear()
            self._mtimes.clear()


prompt_registry = PromptRegistry()


def get_prompt(key: str) -> AgentPrompt:
    return prompt_registry.get(key)
