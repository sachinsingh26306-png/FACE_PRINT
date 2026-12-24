"""Health check endpoint."""

from __future__ import annotations

import time
from datetime import datetime, timezone

from fastapi import APIRouter

from app.core.config import get_settings
from app.core.logging import request_id_var
from app.database.session import check_db_connection
from app.schemas.common import HealthResponse
from app.services.model_service import verify_all_models

router = APIRouter(tags=["health"])

_started_at = time.monotonic()


def reset_start_time() -> None:
    global _started_at
    _started_at = time.monotonic()


@router.get("/health", response_model=HealthResponse)
def get_health() -> HealthResponse:
    settings = get_settings()
    db_ok = check_db_connection()
    models_status = verify_all_models(force_refresh=False)
    overall = "ok" if db_ok and models_status.all_ready else "degraded"

    return HealthResponse(
        status=overall,  # type: ignore[arg-type]
        service=settings.app_name,
        version=settings.app_version,
        phase=settings.phase,
        environment=settings.environment,
        database_connected=db_ok,
        models_ready=models_status.all_ready,
        storage_outside_cloud_sync=settings.data_dir_outside_cloud_sync,
        uptime_seconds=round(time.monotonic() - _started_at, 2),
        timestamp=datetime.now(timezone.utc),
        request_id=request_id_var.get("-"),
    )
