import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse

from app.api.api import api_router
from app.api.deps import preload_models
from app.api.routers import health
from app.core.config import get_settings
from app.core.logging import configure_logging


def create_app() -> FastAPI:
    settings = get_settings()
    configure_logging(settings.log_level)
    logger = logging.getLogger("app")

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        logger.info(
            "Starting %s in %s environment",
            settings.app_name,
            settings.environment,
        )

        # Preload ML models so a missing/broken artifact fails fast at
        # startup, instead of only surfacing on the first prediction request.
        logger.info("Loading ML models...")
        preload_models()
        logger.info("ML models loaded successfully")

        yield
        logger.info("Shutting down %s", settings.app_name)

    app = FastAPI(
        title=settings.app_name,
        description=settings.app_description,
        debug=settings.debug,
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/", include_in_schema=False)
    async def root() -> RedirectResponse:
        return RedirectResponse(url="/docs")

    # /health lives at the root (outside /api/v1) so infra healthchecks can call it directly
    app.include_router(health.router)
    app.include_router(api_router)
    return app


app = create_app()
