"""Service reporting real verification status of pretrained OpenCV Zoo models."""

from __future__ import annotations

from datetime import datetime, timezone

from app.core.config import get_settings
from app.schemas.models import ModelsStatusResponse
from app.vision.model_loader import load_manifest, verify_model_spec
from app.vision.model_registry import MODEL_REGISTRY
from app.vision.pipeline import get_loaded_model_keys

_cached_status: ModelsStatusResponse | None = None


def verify_all_models(*, force_refresh: bool = False) -> ModelsStatusResponse:
    global _cached_status
    if _cached_status is not None and not force_refresh:
        return _cached_status

    settings = get_settings()
    manifest_present = settings.models_manifest_path.is_file()
    manifest = load_manifest(settings.models_manifest_path)
    loaded_keys = get_loaded_model_keys()

    opencv_version: str | None = None
    try:
        import cv2

        opencv_version = cv2.__version__
    except Exception:
        pass

    results = [
        verify_model_spec(
            spec,
            settings.models_dir,
            settings.project_root,
            manifest,
            loaded_keys=loaded_keys,
        )
        for spec in MODEL_REGISTRY
    ]

    response = ModelsStatusResponse(
        all_ready=all(item.ready for item in results),
        opencv_version=opencv_version,
        models_directory=settings.models_dir.relative_to(settings.project_root).as_posix(),
        manifest_present=manifest_present,
        models=results,
        checked_at=datetime.now(timezone.utc),
    )
    _cached_status = response
    return response


def invalidate_model_status_cache() -> None:
    global _cached_status
    _cached_status = None
