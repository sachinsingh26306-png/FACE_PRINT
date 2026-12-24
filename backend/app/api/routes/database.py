"""Local SQLite integrity check, backup, and confirmed restore endpoints."""

from __future__ import annotations

from fastapi import APIRouter
from pydantic import BaseModel

from app.analytics.cache import invalidate_analytics_cache
from app.core.config import get_settings
from app.core.errors import FaceprintError
from app.database.backup import (
    create_database_backup,
    list_database_backups,
    restore_database_backup,
    run_integrity_check,
)
from app.database.experimental import (
    clone_v1_database_to_experimental,
    get_experimental_status,
)
from app.database.session import reset_engine
from app.services.participant_service import invalidate_enrolled_profiles_cache

router = APIRouter(prefix="/database", tags=["database"])


class RestoreRequest(BaseModel):
    filename: str
    confirm: bool = False


class CloneV1Request(BaseModel):
    confirm_consent: bool = False


@router.get("/integrity")
def read_database_integrity() -> dict:
    settings = get_settings()
    return {
        "outside_cloud_sync": settings.data_dir_outside_cloud_sync,
        **run_integrity_check(settings.database_path),
    }


@router.get("/backups")
def read_database_backups() -> dict:
    settings = get_settings()
    items = list_database_backups(settings.data_dir)
    return {
        "backups_directory": str(settings.data_dir / "backups"),
        "outside_cloud_sync": settings.data_dir_outside_cloud_sync,
        "backups": items,
        "count": len(items),
    }


@router.post("/backup")
def create_backup() -> dict:
    settings = get_settings()
    try:
        return create_database_backup(settings.database_path, settings.data_dir, reason="manual")
    except Exception as exc:
        raise FaceprintError(str(exc), code="backup_failed", status_code=500) from exc


@router.post("/restore")
def restore_backup(payload: RestoreRequest) -> dict:
    settings = get_settings()
    try:
        reset_engine()
        result = restore_database_backup(
            payload.filename,
            settings.database_path,
            settings.data_dir,
            confirm=payload.confirm,
        )
        invalidate_analytics_cache()
        invalidate_enrolled_profiles_cache()
        return result
    except ValueError as exc:
        raise FaceprintError(str(exc), code="restore_confirmation_required", status_code=400) from exc
    except FileNotFoundError as exc:
        raise FaceprintError(str(exc), code="backup_not_found", status_code=404) from exc
    except Exception as exc:
        raise FaceprintError(str(exc), code="restore_failed", status_code=500) from exc


@router.get("/experimental-status")
def read_experimental_status() -> dict:
    settings = get_settings()
    return get_experimental_status(
        experimental_db_path=settings.database_path,
        experimental_data_dir=settings.data_dir,
        stable_v1_db_path=settings.stable_v1_database_path,
        experimental_mode=settings.experimental_mode,
    )


@router.post("/clone-from-v1")
def clone_from_v1(payload: CloneV1Request) -> dict:
    settings = get_settings()
    try:
        reset_engine()
        result = clone_v1_database_to_experimental(
            stable_v1_db_path=settings.stable_v1_database_path,
            experimental_db_path=settings.database_path,
            experimental_data_dir=settings.data_dir,
            confirm_consent=payload.confirm_consent,
        )
        invalidate_analytics_cache()
        invalidate_enrolled_profiles_cache()
        return result
    except ValueError as exc:
        raise FaceprintError(str(exc), code="consent_required", status_code=400) from exc
    except FileNotFoundError as exc:
        raise FaceprintError(str(exc), code="v1_database_not_found", status_code=404) from exc
    except Exception as exc:
        raise FaceprintError(str(exc), code="clone_failed", status_code=500) from exc
