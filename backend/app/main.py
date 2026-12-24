"""FastAPI application entry point for Faceprint v1.0.0."""

from __future__ import annotations

import logging
import uuid
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.api.router import api_router
from app.api.routes.health import reset_start_time
from app.core.config import get_settings
from app.core.errors import register_exception_handlers
from app.core.logging import configure_logging, request_id_var
from app.database.backup import create_database_backup, run_integrity_check
from app.database.init_db import init_database
from app.database.models import Participant
from app.database.session import get_session_factory, reset_engine
from app.services.model_service import invalidate_model_status_cache, verify_all_models
from app.vision.pipeline import close_vision_pipeline, get_vision_pipeline

logger = logging.getLogger("faceprint.app")


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncGenerator[None, None]:
    settings = get_settings()
    configure_logging(settings.log_level)
    reset_start_time()
    logger.info(
        "Starting %s v%s (env=%s, outside_cloud_sync=%s)",
        settings.app_name,
        settings.app_version,
        settings.environment,
        settings.data_dir_outside_cloud_sync,
    )

    settings.data_dir.mkdir(parents=True, exist_ok=True)
    settings.models_dir.mkdir(parents=True, exist_ok=True)

    init_database()

    integrity = run_integrity_check(settings.database_path)
    if integrity["ok"]:
        db = get_session_factory()()
        try:
            count = db.query(Participant).count()
        finally:
            db.close()
        if count > 0:
            try:
                create_database_backup(settings.database_path, settings.data_dir, reason="startup")
            except Exception as exc:
                logger.warning("Automatic startup backup skipped: %s", exc)
    else:
        logger.error("Database integrity check reported issues: %s", integrity)

    try:
        get_vision_pipeline().ensure_loaded()
        logger.info("Vision pipeline pre-warmed (YuNet, SFace, MediaPipe)")
    except Exception as exc:
        logger.warning("Vision pipeline pre-warm skipped: %s", exc)

    invalidate_model_status_cache()
    models_status = verify_all_models(force_refresh=True)
    logger.info("Model verification complete: all_ready=%s", models_status.all_ready)

    yield

    logger.info("Shutting down %s", settings.app_name)
    close_vision_pipeline()
    reset_engine()


def _mount_frontend_spa(app: FastAPI, dist_dir: Path) -> None:
    """Serve the built React SPA when frontend/dist exists (release/launcher mode)."""
    index_file = dist_dir / "index.html"
    if not index_file.is_file():
        return

    assets_dir = dist_dir / "assets"
    if assets_dir.is_dir():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

    dist_resolved = dist_dir.resolve()

    @app.get("/{full_path:path}", include_in_schema=False)
    async def serve_spa(full_path: str) -> Response:
        if full_path.startswith("api/"):
            raise HTTPException(status_code=404, detail="API endpoint not found.")
        candidate = (dist_dir / full_path).resolve()
        if full_path and candidate.is_file() and dist_resolved in candidate.parents:
            return FileResponse(str(candidate))
        return FileResponse(str(index_file))


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description="Local-first facial recognition, similarity analysis, and data science platform.",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["Content-Type", "X-Request-ID"],
    )

    @app.middleware("http")
    async def attach_request_id(request: Request, call_next) -> Response:  # type: ignore[no-untyped-def]
        req_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
        token = request_id_var.set(req_id)
        try:
            response = await call_next(request)
            response.headers["X-Request-ID"] = req_id
            return response
        finally:
            request_id_var.reset(token)

    register_exception_handlers(app)
    app.include_router(api_router)
    _mount_frontend_spa(app, settings.project_root / "frontend" / "dist")
    return app


app = create_app()
