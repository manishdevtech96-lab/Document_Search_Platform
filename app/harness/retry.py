"""Retry policy with exponential backoff and jitter."""
import asyncio
import logging
import random
from typing import Awaitable, Callable, Tuple, Type, TypeVar

from app.config import settings

logger = logging.getLogger(__name__)

T = TypeVar("T")


class RetryController:
    def __init__(
        self,
        max_retries: int | None = None,
        base_delay: float = 0.25,
        max_delay: float = 8.0,
        retry_on: Tuple[Type[BaseException], ...] = (Exception,),
    ) -> None:
        self.max_retries = settings.MAX_RETRIES if max_retries is None else max_retries
        self.base_delay = base_delay
        self.max_delay = max_delay
        self.retry_on = retry_on

    async def execute_with_retry(self, func: Callable[[], Awaitable[T]], *, label: str = "step") -> T:
        last_exc: BaseException | None = None
        for attempt in range(self.max_retries + 1):
            try:
                return await func()
            except self.retry_on as exc:
                last_exc = exc
                if attempt >= self.max_retries:
                    break
                delay = min(self.base_delay * (2**attempt), self.max_delay)
                delay += random.uniform(0, delay * 0.25)
                logger.warning(
                    "%s failed (attempt %d/%d): %s - retrying in %.2fs",
                    label, attempt + 1, self.max_retries + 1, exc, delay,
                )
                await asyncio.sleep(delay)
        assert last_exc is not None
        logger.error("%s exhausted %d attempts: %s", label, self.max_retries + 1, last_exc)
        raise last_exc


RetryHandler = RetryController
