"""Stateless 1:1 facial comparison endpoint (images or enrolled profiles)."""

from __future__ import annotations

import time

from fastapi import APIRouter, Depends, File, Form, UploadFile
from sqlalchemy.orm import Session

from app.core.errors import FaceprintError
from app.database.session import get_db
from app.services.participant_service import get_participant_representative_embedding
from app.vision.config import DEFAULT_VISION_CONFIG
from app.vision.embedder import InvalidEmbeddingError, cosine_similarity, euclidean_distance
from app.vision.pipeline import decode_image_bytes, get_vision_pipeline, resize_for_inference

router = APIRouter(tags=["compare"])

MAX_IMAGE_BYTES = 10 * 1024 * 1024  # 10 MB safety cap


async def _extract_from_upload(upload: UploadFile, label: str):
    raw = await upload.read()
    if len(raw) > MAX_IMAGE_BYTES:
        raise FaceprintError(
            f"Input {label} exceeds 10 MB limit.", code="image_too_large", status_code=400
        )
    frame = decode_image_bytes(raw)
    if frame is None:
        raise FaceprintError(
            f"Input {label} could not be decoded as an image.", code="invalid_image", status_code=400
        )

    frame = resize_for_inference(frame, max_width=640, max_height=480)
    pipeline = get_vision_pipeline()
    faces = pipeline.detector.detect(frame)

    if len(faces) == 0:
        raise FaceprintError(
            f"No face detected in input {label}. Please provide a clear frontal face.",
            code="no_face_detected",
            status_code=400,
        )
    if len(faces) > 1:
        raise FaceprintError(
            f"Multiple faces ({len(faces)}) detected in input {label}. Provide exactly one face.",
            code="multiple_faces_detected",
            status_code=400,
        )

    face = faces[0]
    try:
        emb = pipeline.embedder.extract(frame, face)
    except InvalidEmbeddingError as exc:
        raise FaceprintError(f"Failed to extract embedding for input {label}: {exc}", code="embedding_failed", status_code=400) from exc

    landmarks = pipeline.landmarker.analyze(frame, face)
    return emb.vector, {
        "source": "image",
        "label": label,
        "face": face.to_public_dict(),
        "landmarks": landmarks.to_public_dict() if landmarks else None,
        "frame_size": [int(frame.shape[1]), int(frame.shape[0])],
    }


@router.post("/compare")
async def compare_faces(
    image_a: UploadFile | None = File(default=None),
    image_b: UploadFile | None = File(default=None),
    participant_a_id: str | None = Form(default=None),
    participant_b_id: str | None = Form(default=None),
    db: Session = Depends(get_db),
) -> dict:
    """Compare two inputs (image uploads, webcam snapshots, or enrolled participant IDs).

    Images are decoded strictly in memory and never persisted to disk.
    """
    t0 = time.perf_counter()
    rec_cfg = DEFAULT_VISION_CONFIG.recognition

    has_a = image_a is not None or bool(participant_a_id)
    has_b = image_b is not None or bool(participant_b_id)
    if not has_a or not has_b:
        raise FaceprintError(
            "Both comparison inputs (A and B) are required.",
            code="missing_comparison_inputs",
            status_code=400,
        )

    if image_a is not None:
        vec_a, meta_a = await _extract_from_upload(image_a, "A")
    else:
        assert participant_a_id is not None
        p_a, vec_a = get_participant_representative_embedding(db, participant_a_id, expected_dim=rec_cfg.embedding_dim)
        meta_a = {
            "source": "participant",
            "label": "A",
            "participant_id": p_a.id,
            "display_name": p_a.display_name,
            "sample_count": p_a.sample_count,
            "face": None,
            "landmarks": None,
        }

    if image_b is not None:
        vec_b, meta_b = await _extract_from_upload(image_b, "B")
    else:
        assert participant_b_id is not None
        p_b, vec_b = get_participant_representative_embedding(db, participant_b_id, expected_dim=rec_cfg.embedding_dim)
        meta_b = {
            "source": "participant",
            "label": "B",
            "participant_id": p_b.id,
            "display_name": p_b.display_name,
            "sample_count": p_b.sample_count,
            "face": None,
            "landmarks": None,
        }

    cos_sim = cosine_similarity(vec_a, vec_b, expected_dim=rec_cfg.embedding_dim)
    l2_dist = euclidean_distance(vec_a, vec_b, expected_dim=rec_cfg.embedding_dim)

    if cos_sim >= rec_cfg.compare_match_threshold:
        assessment = "match"
        assessment_label = "Likely Same Person"
        explanation = "Cosine similarity meets or exceeds the provisional comparison threshold."
    elif cos_sim >= rec_cfg.compare_uncertain_low:
        assessment = "uncertain"
        assessment_label = "Inconclusive"
        explanation = "Similarity falls inside the uncertain band. Try clearer, evenly lit frontal captures."
    else:
        assessment = "no_match"
        assessment_label = "Different Individuals"
        explanation = "Cosine similarity is below the provisional comparison threshold."

    latency_ms = round((time.perf_counter() - t0) * 1000, 1)

    return {
        "cosine_similarity": round(cos_sim, 4),
        "euclidean_distance": round(l2_dist, 4),
        "assessment": assessment,
        "assessment_label": assessment_label,
        "explanation": explanation,
        "thresholds": {
            "match": rec_cfg.compare_match_threshold,
            "uncertain_low": rec_cfg.compare_uncertain_low,
            "provisional": True,
        },
        "input_a": meta_a,
        "input_b": meta_b,
        "latency_ms": latency_ms,
        "model_version": f"{rec_cfg.model_name}-{rec_cfg.model_version}",
        "note": (
            "Cosine similarity is a geometric vector metric, not a probability or verified accuracy "
            "percentage. Provisional thresholds are academic defaults pending Phase 3 evaluation."
        ),
    }
