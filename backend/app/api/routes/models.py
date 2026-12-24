"""Pretrained model availability and verification endpoint."""

from __future__ import annotations

from fastapi import APIRouter, Query

from app.schemas.models import ModelsStatusResponse
from app.services.model_service import verify_all_models

router = APIRouter(tags=["models"])


@router.get("/models/status", response_model=ModelsStatusResponse)
def read_models_status(
    refresh: bool = Query(default=False, description="Re-run file integrity and OpenCV model loading checks."),
) -> ModelsStatusResponse:
    return verify_all_models(force_refresh=refresh)
