from fastapi import APIRouter, Depends

from app.api.chat import router as chat_router
from app.api.deps import require_api_key
from app.api.documents import router as documents_router
from app.api.health import router as health_router
from app.api.ingestion import router as ingestion_router
from app.api.search import router as search_router

#: Health is unauthenticated so orchestrators can probe it; everything else
#: requires an API key.
public_router = APIRouter(prefix="/api/v1")
public_router.include_router(health_router)

api_router = APIRouter(prefix="/api/v1", dependencies=[Depends(require_api_key)])
api_router.include_router(documents_router)
api_router.include_router(ingestion_router)
api_router.include_router(search_router)
api_router.include_router(chat_router)

__all__ = ["api_router", "public_router", "chat_router"]
