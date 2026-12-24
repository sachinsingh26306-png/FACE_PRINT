"""Guided enrollment session control endpoints and vision configuration."""

from __future__ import annotations

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.core.errors import FaceprintError
from app.database.models import Participant
from app.database.session import get_db
from app.services.participant_service import save_completed_enrollment
from app.vision.config import DEFAULT_VISION_CONFIG
from app.vision.pipeline import get_vision_pipeline

router = APIRouter(tags=["enrollment"])


class StartEnrollmentRequest(BaseModel):
    display_name: str | None = Field(default=None, max_length=120)
    participant_id: str | None = Field(default=None, max_length=36)
    consent_given: bool
    consent_notes: str | None = Field(default=None, max_length=500)


@router.get("/vision/config")
def read_vision_config() -> dict:
    pipeline = get_vision_pipeline()
    landmark_backend = "unknown"
    try:
        landmark_backend = pipeline.landmarker.backend
    except Exception:
        pass
    return {
        **DEFAULT_VISION_CONFIG.to_public_dict(),
        "landmark_backend": landmark_backend,
    }


@router.post("/enrollment/start")
def start_enrollment(payload: StartEnrollmentRequest, db: Session = Depends(get_db)) -> dict:
    if not payload.consent_given:
        raise FaceprintError(
            "Explicit biometric processing consent is required before starting enrollment.",
            code="consent_required",
            status_code=400,
        )

    display_name = (payload.display_name or "").strip()
    if payload.participant_id:
        existing = db.get(Participant, payload.participant_id)
        if existing is None:
            raise FaceprintError("Participant not found.", code="participant_not_found", status_code=404)
        display_name = existing.display_name

    if not display_name:
        raise FaceprintError(
            "Participant display name is required.",
            code="display_name_required",
            status_code=400,
        )

    pipeline = get_vision_pipeline()
    pipeline.ensure_loaded()
    try:
        session_state = pipeline.sessions.create(
            display_name=display_name,
            participant_id=payload.participant_id,
            consent_given=payload.consent_given,
            consent_notes=payload.consent_notes,
        )
    except ValueError as exc:
        raise FaceprintError(str(exc), code="enrollment_start_error", status_code=400) from exc

    return {
        **session_state.progress_payload(),
        "display_name": session_state.display_name,
        "participant_id": session_state.participant_id,
    }


@router.post("/enrollment/{session_id}/retry")
def retry_enrollment(session_id: str) -> dict:
    pipeline = get_vision_pipeline()
    session_state = pipeline.sessions.get(session_id)
    if session_state is None:
        raise FaceprintError("Enrollment session not found.", code="session_not_found", status_code=404)
    session_state.reset_capture()
    return session_state.progress_payload()


@router.post("/enrollment/{session_id}/cancel")
def cancel_enrollment(session_id: str) -> dict:
    pipeline = get_vision_pipeline()
    existed = pipeline.sessions.cancel(session_id)
    return {"cancelled": True, "session_id": session_id, "was_active": existed}


@router.post("/enrollment/{session_id}/save")
def save_enrollment(session_id: str, db: Session = Depends(get_db)) -> dict:
    pipeline = get_vision_pipeline()
    session_state = pipeline.sessions.get(session_id)
    if session_state is None:
        raise FaceprintError("Enrollment session not found.", code="session_not_found", status_code=404)

    result = save_completed_enrollment(db, session_state)
    pipeline.sessions.remove(session_id)
    return result
