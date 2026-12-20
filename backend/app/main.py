"""SIGNOVA FastAPI application.

Run from the repository root:
    .venv\\Scripts\\python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
"""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from .api import datasets, feedback, image_datasets, language, recognition, system, ws
from .core.config import Settings, get_settings
from .core.errors import install_error_handlers
from .services.container import APP_VERSION, Services


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    logging.basicConfig(level=settings.log_level, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        svc = Services(settings)
        svc.startup()
        app.state.services = svc
        yield
        svc.shutdown()

    app = FastAPI(
        title="SIGNOVA API",
        version=APP_VERSION,
        description="Offline-first two-way Indian Sign Language communication platform. "
                    "See docs/API_CONTRACT.md for the full frontend integration contract.",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
        allow_headers=["*"],
    )
    install_error_handlers(app)
    for r in (system.router, recognition.router, datasets.router, image_datasets.router, language.router,
              feedback.router, ws.router):
        app.include_router(r)

    # The backend is API-only; give people who open it in a browser a pointer instead of a bare 404.
    @app.get("/", include_in_schema=False)
    def root() -> dict:
        return {
            "app": "SIGNOVA API",
            "version": APP_VERSION,
            "status": "ok",
            "message": "This is the backend API. Open the SIGNOVA app (frontend, default http://127.0.0.1:5173) "
                       "to use it.",
            "links": {"api_docs": "/docs", "health": "/api/health", "system_status": "/api/system/status"},
        }

    @app.get("/favicon.ico", include_in_schema=False)
    def favicon() -> Response:
        return Response(status_code=204)
    settings.assets_dir.mkdir(parents=True, exist_ok=True)
    app.mount("/media/signs", StaticFiles(directory=str(settings.assets_dir)), name="sign-media")
    return app


app = create_app()
