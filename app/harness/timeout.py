"""Hard execution-time boundaries for agent and inference steps."""
import asyncio
import logging
from typing import Awaitable, Callable, TypeVar

logger = logging.getLogger(__name__)

T = TypeVar("T")


class StepTimeoutError(TimeoutError):
    pass


class TimeoutController:
    @staticmethod
    async def run_with_timeout(
        func: Callable[[], Awaitable[T]], timeout_seconds: float = 30.0, *, label: str = "step"
    ) -> T:
        try:
            return await asyncio.wait_for(func(), timeout=timeout_seconds)
        except asyncio.TimeoutError as exc:
            logger.error("%s timed out after %.1fs", label, timeout_seconds)
            raise StepTimeoutError(f"{label} exceeded its {timeout_seconds:.0f}s time budget.") from exc


TimeoutHandler = TimeoutController
