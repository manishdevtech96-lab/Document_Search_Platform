"""Agent tool permissions.

Enforced by :class:`app.agents.tools.GuardedTool`, which refuses to execute a tool
an agent is not authorised for. Not advisory documentation.
"""
import logging
from typing import Dict, Tuple

logger = logging.getLogger(__name__)


class ToolPermissionDenied(PermissionError):
    pass


class ExecutionPolicy:
    """Allow-list of tools each agent role may invoke."""

    AGENT_TOOL_ALLOWLIST: Dict[str, Tuple[str, ...]] = {
        "Query Analysis Agent": (),
        "Retrieval Agent": ("document_vector_search",),
        "Validation Agent": (),
        "Answer Agent": (),
    }

    @classmethod
    def validate_tool_permission(cls, agent_name: str, tool_name: str) -> bool:
        return tool_name in cls.AGENT_TOOL_ALLOWLIST.get(agent_name, ())

    @classmethod
    def enforce(cls, agent_name: str, tool_name: str) -> None:
        if not cls.validate_tool_permission(agent_name, tool_name):
            logger.warning("Blocked tool '%s' for agent '%s'.", tool_name, agent_name)
            raise ToolPermissionDenied(
                f"Agent '{agent_name}' is not permitted to use tool '{tool_name}'."
            )
