"""Execution harness: every pipeline step runs under a span, a retry policy and a timeout."""
import logging
import time
from typing import Awaitable, Callable, Optional, Tuple, Type, TypeVar

from app.harness.policies import ExecutionPolicy
from app.harness.retry import RetryController
from app.harness.timeout import TimeoutController
from app.observability import semconv as sc
from app.observability.phoenix_tracing import set_output, span

logger = logging.getLogger(__name__)

T = TypeVar("T")


class AIHarnessOrchestrator:
    """Wraps a unit of work with observability and failure controls."""

    def __init__(
        self,
        max_retries: Optional[int] = None,
        retry_on: Tuple[Type[BaseException], ...] = (Exception,),
    ) -> None:
        self.retry_controller = RetryController(max_retries=max_retries, retry_on=retry_on)
        self.policy = ExecutionPolicy()

    async def run_step(
        self,
        step_name: str,
        func: Callable[[], Awaitable[T]],
        *,
        timeout: float = 60.0,
        span_kind: str = sc.SpanKind.CHAIN,
        input_value: Optional[str] = None,
        record_output: bool = True,
    ) -> T:
        started = time.perf_counter()
        with span(step_name, span_kind, input_value=input_value) as step_span:
            result = await TimeoutController.run_with_timeout(
                lambda: self.retry_controller.execute_with_retry(func, label=step_name),
                timeout_seconds=timeout,
                label=step_name,
            )
            elapsed_ms = int((time.perf_counter() - started) * 1000)
            step_span.set_attribute("step.latency_ms", elapsed_ms)
            if record_output and result is not None:
                set_output(step_span, result)
            logger.debug("[HARNESS] %s completed in %dms", step_name, elapsed_ms)
            return result
