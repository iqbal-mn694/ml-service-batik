from fastapi import APIRouter

from app.api.routers import batik_demand
from app.core.config import get_settings

# routes
api_router = APIRouter(prefix=get_settings().api_v1_prefix)
api_router.include_router(batik_demand.router)
