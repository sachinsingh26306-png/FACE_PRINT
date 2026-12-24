"""Binary WebSocket endpoints for live guided enrollment and facial recognition.

Frames are transmitted as raw binary JPEG bytes (ArrayBuffer) rather than base64.
Each message is processed synchronously in a worker thread with zero queuing on the
client side and no raw image storage on disk.
"""

from __future__ import annotations

import asyncio
import logging
import time

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from app.core.config import get_settings
from app.database.session import get_session_factory
from app.services.participant_service import (
    get_cached_enrolled_profiles,
    try_get_cached_enrolled_profiles,
)
from app.vision.pipeline import decode_image_bytes, get_vision_pipeline, resize_for_inference
from app.vision.quality import assess_face_quality
from app.vision.recognition import MatchStabilizer, match_embedding

logger = logging.getLogger("faceprint.ws")

router = APIRouter(tags=["realtime"])


def _is_origin_allowed(websocket: WebSocket) -> bool:
    """Reject cross-origin WebSocket connections outside configured local origins."""
    origin = websocket.headers.get("origin")
    if not origin:
        # Allow local non-browser clients (e.g. smoke tests/CLI)
        return True
    allowed = set(get_settings().cors_origins)
    return origin in allowed


def _process_enroll_frame(session_state, raw_bytes: bytes) -> dict:
    t0 = time.perf_counter()
    pipeline = get_vision_pipeline()
    frame = decode_image_bytes(raw_bytes)
    if frame is None:
        return {
            **session_state.progress_payload(),
            "sample_accepted": False,
            "instruction": "Invalid frame received",
            "faces": [],
            "landmarks": None,
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
        }

    frame = resize_for_inference(
        frame,
        max_width=pipeline.config.inference_width,
        max_height=pipeline.config.inference_height,
    )
    faces = pipeline.detector.detect(frame)
    primary = faces[0] if len(faces) == 1 else None

    quality = assess_face_quality(frame, primary) if primary is not None else None
    landmarks = pipeline.landmarker.analyze(frame, primary) if primary is not None else None
    raw_pose = landmarks.pose if landmarks is not None else None
    lm_backend = landmarks.backend if landmarks is not None else pipeline.landmarker.backend

    obs = session_state.process_frame_observation(
        face_count=len(faces),
        quality=quality,
        raw_pose=raw_pose,
        landmark_backend=lm_backend,
        bbox_dict=primary.to_public_dict()["bbox"] if primary is not None else None,
        embedding_supplier=(lambda: pipeline.extract_embedding_for_face(frame, primary))
        if primary is not None
        else (lambda: (_ for _ in ()).throw(ValueError("No face"))),
    )

    return {
        **obs,
        "faces": [f.to_public_dict() for f in faces],
        "landmarks": landmarks.to_public_dict() if landmarks is not None else None,
        "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
    }


def _process_recognize_frame(raw_bytes: bytes, profiles, stabilizer: MatchStabilizer) -> dict:
    t0 = time.perf_counter()
    pipeline = get_vision_pipeline()
    frame = decode_image_bytes(raw_bytes)
    if frame is None:
        return {
            "status": "error",
            "message": "Invalid frame received",
            "faces": [],
            "landmarks": None,
            "match": None,
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
        }

    frame = resize_for_inference(
        frame,
        max_width=pipeline.config.inference_width,
        max_height=pipeline.config.inference_height,
    )
    faces = pipeline.detector.detect(frame)

    if len(faces) == 0:
        stabilizer.reset()
        return {
            "status": "no_face",
            "message": "Position a face inside the camera frame",
            "faces": [],
            "landmarks": None,
            "match": None,
            "enrolled_count": len(profiles),
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
        }

    if len(faces) > 1:
        stabilizer.reset()
        return {
            "status": "multiple_faces",
            "message": "Only one face should be visible for recognition",
            "faces": [f.to_public_dict() for f in faces],
            "landmarks": None,
            "match": None,
            "enrolled_count": len(profiles),
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
        }

    primary = faces[0]
    quality = assess_face_quality(frame, primary, require_centering=False)

    if not quality.accepted:
        stabilizer.reset()
        return {
            "status": "poor_quality",
            "message": quality.primary_message or "Improve lighting or hold still",
            "faces": [primary.to_public_dict()],
            "landmarks": None,
            "quality": quality.to_meta_dict(),
            "match": None,
            "enrolled_count": len(profiles),
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
        }

    if not profiles:
        return {
            "status": "empty_database",
            "message": "No consented participants enrolled yet",
            "faces": [primary.to_public_dict()],
            "landmarks": None,
            "quality": quality.to_meta_dict(),
            "match": {
                "status": "empty_database",
                "participant_id": None,
                "display_name": None,
                "similarity": None,
                "second_best_similarity": None,
                "threshold_used": pipeline.config.recognition.match_threshold,
                "reason": "No enrolled participants in local database.",
                "threshold_is_provisional": True,
            },
            "enrolled_count": 0,
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
        }

    emb = pipeline.extract_embedding_for_face(frame, primary)
    raw_match = match_embedding(emb.vector, profiles, thresholds=pipeline.config.recognition)
    stable_match = stabilizer.push(raw_match)

    return {
        "status": stable_match.status,
        "message": stable_match.reason,
        "faces": [primary.to_public_dict()],
        "landmarks": None,
        "quality": quality.to_meta_dict(),
        "match": stable_match.to_public_dict(),
        "enrolled_count": len(profiles),
        "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
    }


@router.websocket("/ws/enroll/{session_id}")
async def ws_enroll(websocket: WebSocket, session_id: str) -> None:
    if not _is_origin_allowed(websocket):
        await websocket.close(code=4403)
        return
    await websocket.accept()
    pipeline = get_vision_pipeline()
    session_state = pipeline.sessions.get(session_id)
    if session_state is None:
        await websocket.send_json({"error": "Enrollment session not found.", "code": "session_not_found"})
        await websocket.close(code=4404)
        return

    try:
        while True:
            raw_bytes = await websocket.receive_bytes()
            current = pipeline.sessions.get(session_id)
            if current is None:
                await websocket.send_json({"error": "Enrollment session ended.", "code": "session_ended"})
                await websocket.close(code=4410)
                return
            result = await asyncio.to_thread(_process_enroll_frame, current, raw_bytes)
            await websocket.send_json(result)
    except WebSocketDisconnect:
        logger.debug("Enrollment WS disconnected session=%s", session_id)
    except Exception as exc:
        logger.warning("Enrollment WS error session=%s: %s", session_id, exc)
        try:
            await websocket.send_json({"error": "Frame processing error", "code": "inference_error"})
        except Exception:
            pass


@router.websocket("/ws/recognize")
async def ws_recognize(websocket: WebSocket) -> None:
    if not _is_origin_allowed(websocket):
        await websocket.close(code=4403)
        return
    await websocket.accept()
    pipeline = get_vision_pipeline()
    stabilizer = MatchStabilizer()

    def _get_profiles():
        dim = pipeline.config.recognition.embedding_dim
        cached = try_get_cached_enrolled_profiles(expected_dim=dim)
        if cached is not None:
            return cached
        db = get_session_factory()()
        try:
            return get_cached_enrolled_profiles(db, expected_dim=dim)
        finally:
            db.close()

    try:
        while True:
            raw_bytes = await websocket.receive_bytes()
            profiles = await asyncio.to_thread(_get_profiles)
            result = await asyncio.to_thread(_process_recognize_frame, raw_bytes, profiles, stabilizer)
            await websocket.send_json(result)
    except WebSocketDisconnect:
        logger.debug("Recognition WS disconnected")
    except Exception as exc:
        logger.warning("Recognition WS error: %s", exc)
        try:
            await websocket.send_json({"error": "Recognition frame error", "code": "inference_error"})
        except Exception:
            pass
