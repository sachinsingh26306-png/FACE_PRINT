"""Persistence service for consented participants, multi-session enrollments, and matching profiles."""

from __future__ import annotations

import json
import logging
import threading
from datetime import datetime, timezone

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.analytics.cache import invalidate_analytics_cache
from app.analytics.model_lab import invalidate_model_lab_cache
from app.core.errors import FaceprintError
from app.database.models import EnrollmentSession, FaceEmbedding, Participant
from app.vision.embedder import (
    InvalidEmbeddingError,
    compute_representative_embedding,
    embedding_from_bytes,
)
from app.vision.enrollment import EnrollmentSessionState, EnrollmentState, POSE_ORDER
from app.vision.recognition import EnrolledProfile

logger = logging.getLogger("faceprint.services.participants")

_enrolled_cache_lock = threading.Lock()
_enrolled_cache: dict[int, list[EnrolledProfile]] = {}


def invalidate_enrolled_profiles_cache() -> None:
    """Clear in-memory recognition profiles whenever participant data changes."""
    with _enrolled_cache_lock:
        _enrolled_cache.clear()


def try_get_cached_enrolled_profiles(expected_dim: int = 128) -> list[EnrolledProfile] | None:
    """Return cached recognition profiles without touching SQLite, or None on cache miss."""
    with _enrolled_cache_lock:
        cached = _enrolled_cache.get(expected_dim)
        return list(cached) if cached is not None else None


def get_cached_enrolled_profiles(db: Session, expected_dim: int = 128) -> list[EnrolledProfile]:
    """Return validated recognition profiles from memory, loading from SQLite only on miss."""
    cached = try_get_cached_enrolled_profiles(expected_dim)
    if cached is not None:
        return cached
    loaded = load_enrolled_profiles(db, expected_dim=expected_dim)
    with _enrolled_cache_lock:
        _enrolled_cache[expected_dim] = list(loaded)
    return loaded


def _participant_pose_coverage(db: Session, participant_id: str) -> dict[str, int]:
    rows = db.execute(
        select(FaceEmbedding.pose_category, func.count())
        .where(FaceEmbedding.participant_id == participant_id)
        .group_by(FaceEmbedding.pose_category)
    ).all()
    counts = {pose: 0 for pose in POSE_ORDER}
    for pose, cnt in rows:
        counts[str(pose)] = int(cnt)
    return counts


def _serialize_session(session_obj: EnrollmentSession) -> dict:
    return {
        "id": session_obj.id,
        "participant_id": session_obj.participant_id,
        "status": session_obj.status,
        "pose_targets": json.loads(session_obj.pose_targets_json),
        "pose_counts": json.loads(session_obj.pose_counts_json),
        "accepted_count": session_obj.accepted_count,
        "rejected_count": session_obj.rejected_count,
        "landmark_backend": session_obj.landmark_backend,
        "started_at": session_obj.started_at.isoformat(),
        "completed_at": session_obj.completed_at.isoformat() if session_obj.completed_at else None,
    }


def list_participants(db: Session) -> list[dict]:
    participants = db.scalars(select(Participant).order_by(Participant.created_at.desc())).all()
    results: list[dict] = []
    for p in participants:
        session_count = int(
            db.scalar(
                select(func.count())
                .select_from(EnrollmentSession)
                .where(EnrollmentSession.participant_id == p.id)
            )
            or 0
        )
        pose_coverage = _participant_pose_coverage(db, p.id)
        total_samples = sum(pose_coverage.values())
        results.append(
            {
                "id": p.id,
                "display_name": p.display_name,
                "consent_given": p.consent_given,
                "consent_recorded_at": p.consent_recorded_at.isoformat() if p.consent_recorded_at else None,
                "sample_count": total_samples,
                "session_count": session_count,
                "pose_coverage": pose_coverage,
                "has_representative_embedding": p.representative_embedding_blob is not None,
                "model_version": p.representative_model_version,
                "created_at": p.created_at.isoformat(),
                "updated_at": p.updated_at.isoformat(),
            }
        )
    return results


def get_participant_detail(db: Session, participant_id: str) -> dict:
    participant = db.get(Participant, participant_id)
    if participant is None:
        raise FaceprintError("Participant not found.", code="participant_not_found", status_code=404)

    sessions = db.scalars(
        select(EnrollmentSession)
        .where(EnrollmentSession.participant_id == participant_id)
        .order_by(EnrollmentSession.started_at.desc())
    ).all()
    pose_coverage = _participant_pose_coverage(db, participant_id)

    avg_quality = db.scalar(
        select(func.avg(FaceEmbedding.quality_score)).where(FaceEmbedding.participant_id == participant_id)
    )

    return {
        "id": participant.id,
        "display_name": participant.display_name,
        "consent_given": participant.consent_given,
        "consent_recorded_at": participant.consent_recorded_at.isoformat() if participant.consent_recorded_at else None,
        "sample_count": sum(pose_coverage.values()),
        "session_count": len(sessions),
        "pose_coverage": pose_coverage,
        "average_quality_score": round(float(avg_quality), 3) if avg_quality is not None else None,
        "has_representative_embedding": participant.representative_embedding_blob is not None,
        "model_version": participant.representative_model_version,
        "created_at": participant.created_at.isoformat(),
        "updated_at": participant.updated_at.isoformat(),
        "sessions": [_serialize_session(s) for s in sessions],
    }


def rename_participant(db: Session, participant_id: str, new_name: str) -> dict:
    cleaned = new_name.strip()
    if not cleaned:
        raise FaceprintError("Display name cannot be empty.", code="invalid_name", status_code=400)

    participant = db.get(Participant, participant_id)
    if participant is None:
        raise FaceprintError("Participant not found.", code="participant_not_found", status_code=404)

    participant.display_name = cleaned
    db.commit()
    db.refresh(participant)
    invalidate_analytics_cache()
    invalidate_enrolled_profiles_cache()
    invalidate_model_lab_cache()
    return get_participant_detail(db, participant.id)


def delete_participant(db: Session, participant_id: str) -> dict:
    participant = db.get(Participant, participant_id)
    if participant is None:
        raise FaceprintError("Participant not found.", code="participant_not_found", status_code=404)

    emb_count = int(
        db.scalar(
            select(func.count())
            .select_from(FaceEmbedding)
            .where(FaceEmbedding.participant_id == participant_id)
        )
        or 0
    )
    sess_count = int(
        db.scalar(
            select(func.count())
            .select_from(EnrollmentSession)
            .where(EnrollmentSession.participant_id == participant_id)
        )
        or 0
    )

    db.delete(participant)
    db.commit()
    invalidate_analytics_cache()
    invalidate_enrolled_profiles_cache()
    invalidate_model_lab_cache()
    logger.info(
        "Deleted participant profile id=%s (cascaded sessions=%d embeddings=%d)",
        participant_id,
        sess_count,
        emb_count,
    )
    return {
        "deleted": True,
        "participant_id": participant_id,
        "deleted_sessions": sess_count,
        "deleted_embeddings": emb_count,
    }


def list_participant_sessions(db: Session, participant_id: str) -> list[dict]:
    if db.get(Participant, participant_id) is None:
        raise FaceprintError("Participant not found.", code="participant_not_found", status_code=404)
    sessions = db.scalars(
        select(EnrollmentSession)
        .where(EnrollmentSession.participant_id == participant_id)
        .order_by(EnrollmentSession.started_at.desc())
    ).all()
    return [_serialize_session(s) for s in sessions]


def save_completed_enrollment(db: Session, session_state: EnrollmentSessionState) -> dict:
    """Atomically validate and persist a completed enrollment session and all embeddings."""
    if not session_state.consent_given:
        raise FaceprintError("Biometric consent is required.", code="consent_required", status_code=400)

    if not session_state.is_ready_to_save():
        raise FaceprintError(
            "Enrollment session is incomplete; complete all required poses before saving.",
            code="enrollment_incomplete",
            status_code=400,
        )

    session_state.state = EnrollmentState.SAVING
    try:
        session_rep, accepted_samples = session_state.build_validated_bundle()
    except (ValueError, InvalidEmbeddingError) as exc:
        session_state.state = EnrollmentState.ERROR
        session_state.error_message = str(exc)
        raise FaceprintError(str(exc), code="enrollment_validation_failed", status_code=400) from exc

    now = datetime.now(timezone.utc)

    try:
        if session_state.participant_id:
            participant = db.get(Participant, session_state.participant_id)
            if participant is None:
                raise FaceprintError(
                    "Target participant not found.", code="participant_not_found", status_code=404
                )
            participant.consent_given = True
            participant.consent_recorded_at = now
            if session_state.consent_notes:
                participant.consent_notes = session_state.consent_notes
        else:
            participant = Participant(
                display_name=session_state.display_name,
                consent_given=True,
                consent_recorded_at=now,
                consent_notes=session_state.consent_notes,
            )
            db.add(participant)
            db.flush()

        enroll_row = EnrollmentSession(
            id=session_state.session_id,
            participant_id=participant.id,
            status="completed",
            pose_targets_json=json.dumps(session_state.targets),
            pose_counts_json=json.dumps(session_state.pose_counts),
            accepted_count=len(accepted_samples),
            rejected_count=session_state.rejected_count,
            calibration_pose_json=(
                json.dumps(session_state.calibration_pose.to_dict())
                if session_state.calibration_pose
                else None
            ),
            landmark_backend=session_state.landmark_backend,
            started_at=session_state.started_at,
            completed_at=now,
        )
        db.add(enroll_row)
        db.flush()

        for sample in accepted_samples:
            db.add(
                FaceEmbedding(
                    face_image_id=None,
                    session_id=enroll_row.id,
                    participant_id=participant.id,
                    model_name=sample.model_name,
                    model_version=sample.model_version,
                    embedding_dim=sample.dim,
                    embedding_blob=sample.embedding.astype("float32").tobytes(),
                    raw_norm=sample.raw_norm,
                    l2_norm=sample.l2_norm,
                    pose_category=sample.pose_category,
                    quality_score=sample.quality_score,
                    quality_meta_json=json.dumps(sample.quality_meta),
                    detection_score=sample.detection_score,
                    bbox_json=json.dumps(sample.bbox_dict),
                    landmarks_json=json.dumps(sample.pose_dict) if sample.pose_dict else None,
                    created_at=sample.captured_at,
                )
            )
        db.flush()

        # Recompute representative embedding across ALL valid sessions for this participant
        all_blobs = db.scalars(
            select(FaceEmbedding.embedding_blob).where(FaceEmbedding.participant_id == participant.id)
        ).all()
        all_vecs = [embedding_from_bytes(blob, expected_dim=accepted_samples[0].dim) for blob in all_blobs]
        combined_rep = compute_representative_embedding(all_vecs, expected_dim=accepted_samples[0].dim) if all_vecs else session_rep

        participant.representative_embedding_blob = combined_rep.astype("float32").tobytes()
        participant.representative_model_version = accepted_samples[0].model_version
        participant.sample_count = len(all_vecs)
        db.commit()
        invalidate_analytics_cache()
        invalidate_enrolled_profiles_cache()
        invalidate_model_lab_cache()

        session_state.state = EnrollmentState.COMPLETED
        session_state.wipe_biometrics()

        logger.info(
            "Saved enrollment session=%s participant=%s samples=%d total_samples=%d",
            enroll_row.id,
            participant.id,
            len(accepted_samples),
            len(all_vecs),
        )
        return {
            "status": "completed",
            "session_id": enroll_row.id,
            "participant": get_participant_detail(db, participant.id),
        }
    except FaceprintError:
        db.rollback()
        session_state.state = EnrollmentState.ERROR
        raise
    except Exception as exc:
        db.rollback()
        session_state.state = EnrollmentState.ERROR
        session_state.error_message = str(exc)
        logger.exception("Failed to save enrollment session=%s", session_state.session_id)
        raise FaceprintError("Failed to persist enrollment session.", code="enrollment_save_failed", status_code=500) from exc


def load_enrolled_profiles(db: Session, expected_dim: int = 128) -> list[EnrolledProfile]:
    """Load validated normalized representative embeddings for live recognition."""
    participants = db.scalars(
        select(Participant).where(Participant.representative_embedding_blob.is_not(None))
    ).all()
    profiles: list[EnrolledProfile] = []
    for p in participants:
        if not p.representative_embedding_blob:
            continue
        try:
            rep = embedding_from_bytes(p.representative_embedding_blob, expected_dim=expected_dim)
            profiles.append(
                EnrolledProfile(
                    participant_id=p.id,
                    display_name=p.display_name,
                    representative=rep,
                    sample_count=p.sample_count,
                )
            )
        except InvalidEmbeddingError:
            logger.warning("Skipping participant id=%s due to invalid representative embedding", p.id)
    return profiles


def get_participant_representative_embedding(db: Session, participant_id: str, expected_dim: int = 128):
    participant = db.get(Participant, participant_id)
    if participant is None:
        raise FaceprintError("Participant not found.", code="participant_not_found", status_code=404)
    if not participant.representative_embedding_blob:
        raise FaceprintError(
            "Selected participant has no enrolled embedding.",
            code="embedding_missing",
            status_code=400,
        )
    vec = embedding_from_bytes(participant.representative_embedding_blob, expected_dim=expected_dim)
    return participant, vec
