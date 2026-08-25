"""Convenience facade over the harness."""
import logging
from typing import Awaitable, Callable, Optional, TypeVar

from app.harness.orchestrator import AIHarnessOrchestrator
from app.harness.policies import ExecutionPolicy
from app.harness.retry import RetryController
from app.harness.timeout import TimeoutController
from app.observability import semconv as sc

logger = logging.getLogger(__name__)

T = TypeVar("T")


class AIHarnessControlLayer:
    def __init__(self, max_retries: Optional[int] = None) -> None:
        self.orchestrator = AIHarnessOrchestrator(max_retries=max_retries)
        self.policy = ExecutionPolicy()
        self.retry_controller = RetryController(max_retries=max_retries)
        self.timeout_controller = TimeoutController()

    async def execute(
        self,
        step_name: str,
        func: Callable[[], Awaitable[T]],
        *,
        timeout: float = 60.0,
        span_kind: str = sc.SpanKind.CHAIN,
        input_value: Optional[str] = None,
    ) -> T:
        return await self.orchestrator.run_step(
            step_name, func, timeout=timeout, span_kind=span_kind, input_value=input_value
        )
