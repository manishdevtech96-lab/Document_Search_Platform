"""Exception handlers producing a single consistent error envelope."""
import logging
import uuid

from fastapi import FastAPI, Request, status
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.config import settings
from app.exceptions import PlatformError
from app.harness.timeout import StepTimeoutError

logger = logging.getLogger(__name__)


def _request_id(request: Request) -> str:
    return getattr(request.state, "request_id", None) or str(uuid.uuid4())


def _envelope(detail: str, code: str, request_id: str) -> dict:
    return {"detail": detail, "code": code, "request_id": request_id}


def register_exception_handlers(app: FastAPI) -> None:
    @app.exception_handler(PlatformError)
    async def _platform_error(request: Request, exc: PlatformError) -> JSONResponse:
        rid = _request_id(request)
        log = logger.warning if exc.status_code < 500 else logger.error
        log("%s (%s): %s [request_id=%s]", type(exc).__name__, exc.code, exc.detail, rid)
        return JSONResponse(
            status_code=exc.status_code,
            content=_envelope(exc.detail, exc.code, rid),
        )

    @app.exception_handler(StepTimeoutError)
    async def _timeout_error(request: Request, exc: StepTimeoutError) -> JSONResponse:
        rid = _request_id(request)
        logger.error("Timeout: %s [request_id=%s]", exc, rid)
        return JSONResponse(
            status_code=504,
            content=_envelope(str(exc), "step_timeout", rid),
        )

    @app.exception_handler(StarletteHTTPException)
    async def _http_error(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        rid = _request_id(request)
        return JSONResponse(
            status_code=exc.status_code,
            content=_envelope(str(exc.detail), f"http_{exc.status_code}", rid),
            headers=getattr(exc, "headers", None),
        )

    @app.exception_handler(RequestValidationError)
    async def _validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        rid = _request_id(request)
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content={
                **_envelope("Request failed validation.", "validation_error", rid),
                "errors": jsonable_encoder(exc.errors()),
            },
        )

    @app.exception_handler(Exception)
    async def _unhandled(request: Request, exc: Exception) -> JSONResponse:
        rid = _request_id(request)
        logger.exception("Unhandled error [request_id=%s]", rid)
        detail = (
            "An internal error occurred."
            if settings.is_production
            else f"{type(exc).__name__}: {exc}"
        )
        return JSONResponse(
            status_code=500,
            content=_envelope(detail, "internal_error", rid),
        )
