"""Phase 2 comprehensive tests: vision validation, quality, enrollment, recognition, and persistence."""

from __future__ import annotations

import io
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from app.core.config import is_cloud_synced_path
from app.database.init_db import init_database
from app.database.migration import migrate_legacy_database_file
from app.database.models import EnrollmentSession, FaceEmbedding, Participant
from app.database.session import create_sqlite_engine
from app.main import app
from app.services.participant_service import (
    delete_participant,
    get_participant_detail,
    list_participants,
    load_enrolled_profiles,
    rename_participant,
    save_completed_enrollment,
)
from app.vision.config import EnrollmentTargets, QualityThresholds, VisionConfig
from app.vision.detector import DetectedFace
from app.vision.embedder import (
    EmbeddingResult,
    InvalidEmbeddingError,
    compute_representative_embedding,
    cosine_similarity,
    euclidean_distance,
    validate_and_normalize,
)
from app.vision.enrollment import EnrollmentSessionManager, EnrollmentState
from app.vision.landmarker import HeadPose
from app.vision.pipeline import get_vision_pipeline
from app.vision.quality import QualityReport, assess_face_quality
from app.vision.recognition import EnrolledProfile, MatchStabilizer, match_embedding


def _unit_vec(seed: int, dim: int = 128) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.normal(size=dim).astype(np.float32)
    return v / np.linalg.norm(v)


def _good_quality() -> QualityReport:
    return QualityReport(
        brightness=128.0,
        contrast=48.0,
        sharpness=120.0,
        blur_score=0.75,
        face_ratio=0.45,
        center_offset_x=0.0,
        center_offset_y=0.0,
        detection_confidence=0.95,
        is_cropped=False,
        overall_score=0.88,
        accepted=True,
        issues=(),
        primary_message=None,
    )


def _make_face(x=180, y=100, w=220, h=260, conf=0.94, img_w=640, img_h=480) -> DetectedFace:
    return DetectedFace(
        x=float(x),
        y=float(y),
        width=float(w),
        height=float(h),
        confidence=conf,
        nx=x / img_w,
        ny=y / img_h,
        nw=w / img_w,
        nh=h / img_h,
        keypoints_norm=((0.45, 0.42), (0.55, 0.42), (0.5, 0.52), (0.46, 0.62), (0.54, 0.62)),
        raw_row=np.zeros(15, dtype=np.float32),
        is_cropped=False,
        height_ratio=h / img_h,
        width_ratio=w / img_w,
        center_offset_x=(x + w / 2) / img_w - 0.5,
        center_offset_y=(y + h / 2) / img_h - 0.5,
    )


# 1. Storage & Migration
def test_cloud_sync_path_detection() -> None:
    assert is_cloud_synced_path(Path(r"C:\Users\Alice\OneDrive\Desktop\FACEPRINT")) is True
    assert is_cloud_synced_path(Path(r"C:\Users\Alice\AppData\Local\FACEPRINT")) is False


def test_legacy_db_migration_preserves_data_without_overwrite(tmp_path: Path) -> None:
    legacy = tmp_path / "legacy.db"
    target = tmp_path / "local" / "faceprint.db"

    eng_src = create_sqlite_engine(legacy)
    init_database(eng_src)
    with Session(eng_src) as session:
        session.add(Participant(display_name="Preserved User", consent_given=True))
        session.commit()
    eng_src.dispose()

    status1 = migrate_legacy_database_file(legacy, target)
    assert status1 == "migrated_from_legacy"
    assert target.is_file()

    # Second run must NOT overwrite target
    status2 = migrate_legacy_database_file(legacy, target)
    assert status2 == "target_already_exists"

    eng_dst = create_sqlite_engine(target)
    with Session(eng_dst) as session:
        assert session.query(Participant).count() == 1
        assert session.query(Participant).first().display_name == "Preserved User"
    eng_dst.dispose()


# 2. Embedding validation & similarity math
def test_embedding_normalization_and_similarity() -> None:
    raw = np.arange(1, 129, dtype=np.float32)
    normed, raw_norm, final_norm = validate_and_normalize(raw)
    assert normed.shape == (128,)
    assert raw_norm > 1.0
    assert abs(final_norm - 1.0) < 1e-4

    assert abs(cosine_similarity(normed, normed) - 1.0) < 1e-5
    assert abs(euclidean_distance(normed, normed)) < 1e-5
    assert abs(cosine_similarity(normed, -normed) - (-1.0)) < 1e-5


def test_invalid_embeddings_rejected() -> None:
    with pytest.raises(InvalidEmbeddingError):
        validate_and_normalize(np.zeros(128, dtype=np.float32))
    with pytest.raises(InvalidEmbeddingError):
        validate_and_normalize(np.full(128, np.nan, dtype=np.float32))
    with pytest.raises(InvalidEmbeddingError):
        validate_and_normalize(np.full(128, np.inf, dtype=np.float32))
    with pytest.raises(InvalidEmbeddingError):
        validate_and_normalize(np.ones(64, dtype=np.float32))
    with pytest.raises(InvalidEmbeddingError):
        compute_representative_embedding([])


# 3. Quality assessment
def test_quality_rejects_dark_and_blurry_frames() -> None:
    dark_frame = np.full((480, 640, 3), 12, dtype=np.uint8)
    face = _make_face()
    report = assess_face_quality(dark_frame, face)
    assert report.accepted is False
    assert "too_dark" in report.issues
    assert "blurry" in report.issues


def test_quality_rejects_tiny_face() -> None:
    rng = np.random.default_rng(7)
    frame = rng.integers(80, 180, size=(480, 640, 3), dtype=np.uint8)
    tiny = _make_face(x=300, y=220, w=32, h=36)
    report = assess_face_quality(frame, tiny)
    assert report.accepted is False
    assert "face_too_small" in report.issues


# 4. Enrollment state machine & redundancy rejection
def test_enrollment_requires_consent_and_handles_cancel() -> None:
    mgr = EnrollmentSessionManager()
    with pytest.raises(ValueError):
        mgr.create(display_name="Alice", participant_id=None, consent_given=False)

    sess = mgr.create(display_name="Alice", participant_id=None, consent_given=True)
    assert sess.state == EnrollmentState.FACE_POSITIONING
    assert mgr.cancel(sess.session_id) is True
    assert mgr.get(sess.session_id) is None


def test_enrollment_state_transitions_and_redundancy_rejection() -> None:
    cfg = VisionConfig(
        enrollment=EnrollmentTargets(front=2, left=1, right=1, up=1, down=1),
        quality=QualityThresholds(min_sample_interval_sec=0.0, max_redundancy_cosine=0.98),
    )
    mgr = EnrollmentSessionManager(config=cfg)
    sess = mgr.create(display_name="Bob", participant_id=None, consent_given=True)

    # Calibrate (3 neutral frames)
    for _ in range(3):
        out = sess.process_frame_observation(
            face_count=1,
            quality=_good_quality(),
            raw_pose=HeadPose(yaw=0.0, pitch=0.0, roll=0.0, source="mediapipe_matrix"),
            landmark_backend="mediapipe",
            bbox_dict={"x": 0.3, "y": 0.2, "w": 0.35, "h": 0.5},
            embedding_supplier=lambda: EmbeddingResult(_unit_vec(1), 9.0, 1.0, 128, "sface", "2021dec"),
        )
    assert sess.state == EnrollmentState.CAPTURING_FRONT
    assert out["calibrated"] is True

    # Multiple faces must be rejected
    multi = sess.process_frame_observation(
        face_count=2,
        quality=_good_quality(),
        raw_pose=HeadPose(yaw=0.0, pitch=0.0, roll=0.0, source="mediapipe_matrix"),
        landmark_backend="mediapipe",
        bbox_dict=None,
        embedding_supplier=lambda: EmbeddingResult(_unit_vec(2), 9.0, 1.0, 128, "sface", "2021dec"),
    )
    assert multi["sample_accepted"] is False
    assert "Only one face" in multi["instruction"]

    # First front sample accepted
    same_vec = _unit_vec(10)
    r1 = sess.process_frame_observation(
        face_count=1,
        quality=_good_quality(),
        raw_pose=HeadPose(yaw=0.0, pitch=0.0, roll=0.0, source="mediapipe_matrix"),
        landmark_backend="mediapipe",
        bbox_dict={"x": 0.3, "y": 0.2, "w": 0.35, "h": 0.5},
        embedding_supplier=lambda: EmbeddingResult(same_vec, 9.0, 1.0, 128, "sface", "2021dec"),
    )
    assert r1["sample_accepted"] is True

    # Identical consecutive vector MUST be rejected as redundant
    r_dup = sess.process_frame_observation(
        face_count=1,
        quality=_good_quality(),
        raw_pose=HeadPose(yaw=0.0, pitch=0.0, roll=0.0, source="mediapipe_matrix"),
        landmark_backend="mediapipe",
        bbox_dict={"x": 0.3, "y": 0.2, "w": 0.35, "h": 0.5},
        embedding_supplier=lambda: EmbeddingResult(same_vec, 9.0, 1.0, 128, "sface", "2021dec"),
    )
    assert r_dup["sample_accepted"] is False

    # Drive remaining distinct samples across all 5 poses
    poses = [
        ("front", HeadPose(0.0, 0.0, 0.0, "mediapipe_matrix"), 11),
        ("left", HeadPose(-22.0, 0.0, 0.0, "mediapipe_matrix"), 12),
        ("right", HeadPose(22.0, 0.0, 0.0, "mediapipe_matrix"), 13),
        ("up", HeadPose(0.0, -14.0, 0.0, "mediapipe_matrix"), 14),
        ("down", HeadPose(0.0, 14.0, 0.0, "mediapipe_matrix"), 15),
    ]
    for _, pose, seed in poses:
        # Push a few frames to overcome EMA smoothing across pose transitions
        for _ in range(5):
            sess.process_frame_observation(
                face_count=1,
                quality=_good_quality(),
                raw_pose=pose,
                landmark_backend="mediapipe",
                bbox_dict={"x": 0.3, "y": 0.2, "w": 0.35, "h": 0.5},
                embedding_supplier=lambda s=seed: EmbeddingResult(_unit_vec(s), 9.0, 1.0, 128, "sface", "2021dec"),
            )
            if sess.state == EnrollmentState.VALIDATING:
                break

    assert sess.state == EnrollmentState.VALIDATING
    assert sess.is_ready_to_save() is True


# 5. Recognition engine
def test_recognition_empty_unknown_ambiguous_and_matched() -> None:
    q = _unit_vec(100)
    assert match_embedding(q, []).status == "empty_database"

    other = _unit_vec(200)
    p_other = EnrolledProfile("p1", "Other", other, 24)
    assert match_embedding(q, [p_other]).status == "unknown"

    p_match = EnrolledProfile("p2", "Alice", q, 24)
    res_match = match_embedding(q, [p_other, p_match])
    assert res_match.status == "matched"
    assert res_match.display_name == "Alice"

    # Ambiguous when two enrolled profiles are nearly identical to query
    p_twin = EnrolledProfile("p3", "Alice Twin", q, 24)
    assert match_embedding(q, [p_match, p_twin]).status == "ambiguous"

    # Temporal stabilizer requires consecutive hits
    stab = MatchStabilizer(window_size=4, required_hits=2)
    assert stab.push(res_match).status == "stabilizing"
    assert stab.push(res_match).status == "matched"


# 6. Multi-session persistence, rename, and cascading delete
def test_multi_session_enrollment_persistence_and_delete(tmp_path: Path) -> None:
    db_file = tmp_path / "phase2_multi.db"
    engine = create_sqlite_engine(db_file)
    try:
        init_database(engine)
        cfg = VisionConfig(
            enrollment=EnrollmentTargets(front=1, left=1, right=1, up=1, down=1),
            quality=QualityThresholds(min_sample_interval_sec=0.0, max_redundancy_cosine=0.99),
        )
        mgr = EnrollmentSessionManager(config=cfg)

        def _complete(sess, seed_base: int):
            for _ in range(3):
                sess.process_frame_observation(
                    face_count=1, quality=_good_quality(),
                    raw_pose=HeadPose(0, 0, 0, "mediapipe_matrix"),
                    landmark_backend="mediapipe", bbox_dict={},
                    embedding_supplier=lambda: EmbeddingResult(_unit_vec(seed_base), 9.0, 1.0, 128, "sface", "2021dec"),
                )
            for idx, pose in enumerate([
                HeadPose(0, 0, 0, "mediapipe_matrix"),
                HeadPose(-22, 0, 0, "mediapipe_matrix"),
                HeadPose(22, 0, 0, "mediapipe_matrix"),
                HeadPose(0, -15, 0, "mediapipe_matrix"),
                HeadPose(0, 15, 0, "mediapipe_matrix"),
            ]):
                for _ in range(5):
                    sess.process_frame_observation(
                        face_count=1, quality=_good_quality(),
                        raw_pose=pose, landmark_backend="mediapipe", bbox_dict={},
                        embedding_supplier=lambda s=seed_base + idx + 1: EmbeddingResult(
                            _unit_vec(s), 9.0, 1.0, 128, "sface", "2021dec"
                        ),
                    )
                    if sess.state == EnrollmentState.VALIDATING:
                        break
            assert sess.is_ready_to_save() is True

        with Session(engine) as db:
            s1 = mgr.create(display_name="Demo User", participant_id=None, consent_given=True)
            _complete(s1, 300)
            saved1 = save_completed_enrollment(db, s1)
            pid = saved1["participant"]["id"]
            assert saved1["participant"]["sample_count"] == 5
            assert saved1["participant"]["session_count"] == 1

            # Second session for same participant
            s2 = mgr.create(display_name="Demo User", participant_id=pid, consent_given=True)
            _complete(s2, 400)
            saved2 = save_completed_enrollment(db, s2)
            assert saved2["participant"]["sample_count"] == 10
            assert saved2["participant"]["session_count"] == 2

            # Rename
            renamed = rename_participant(db, pid, "Renamed User")
            assert renamed["display_name"] == "Renamed User"
            assert len(list_participants(db)) == 1
            assert len(load_enrolled_profiles(db)) == 1

            # Delete cascades to sessions & embeddings
            deleted = delete_participant(db, pid)
            assert deleted["deleted_sessions"] == 2
            assert deleted["deleted_embeddings"] == 10
            assert db.query(Participant).count() == 0
            assert db.query(EnrollmentSession).count() == 0
            assert db.query(FaceEmbedding).count() == 0
    finally:
        engine.dispose()


# 7. API error handling & live real-model inference test
def test_enrollment_api_rejects_without_consent() -> None:
    with TestClient(app) as client:
        res = client.post("/api/enrollment/start", json={"display_name": "No Consent", "consent_given": False})
    assert res.status_code == 400
    assert res.json()["error"]["code"] == "consent_required"


def test_real_model_inference_and_compare_api() -> None:
    url = "https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/lena.jpg"
    req = urllib.request.Request(url, headers={"User-Agent": "FACEPRINT-Test/1.0"})
    raw = urllib.request.urlopen(req, timeout=20).read()
    img = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    flipped = cv2.flip(img, 1)
    _, jpg_a = cv2.imencode(".jpg", img)
    _, jpg_b = cv2.imencode(".jpg", flipped)

    with TestClient(app) as client:
        res = client.post(
            "/api/compare",
            files={
                "image_a": ("a.jpg", io.BytesIO(jpg_a.tobytes()), "image/jpeg"),
                "image_b": ("b.jpg", io.BytesIO(jpg_b.tobytes()), "image/jpeg"),
            },
        )
    assert res.status_code == 200
    body = res.json()
    assert 0.5 < body["cosine_similarity"] <= 1.0
    assert body["euclidean_distance"] >= 0.0
    assert body["input_a"]["landmarks"]["landmark_count"] == 478
    assert body["input_a"]["landmarks"]["backend"] == "mediapipe"
    assert body["thresholds"]["provisional"] is True

    # Blank image must be rejected
    blank = np.zeros((480, 640, 3), dtype=np.uint8)
    _, jpg_blank = cv2.imencode(".jpg", blank)
    with TestClient(app) as client:
        res_blank = client.post(
            "/api/compare",
            files={
                "image_a": ("a.jpg", io.BytesIO(jpg_a.tobytes()), "image/jpeg"),
                "image_b": ("blank.jpg", io.BytesIO(jpg_blank.tobytes()), "image/jpeg"),
            },
        )
    assert res_blank.status_code == 400
    assert res_blank.json()["error"]["code"] == "no_face_detected"


def test_real_pipeline_vision_config_endpoint() -> None:
    with TestClient(app) as client:
        res = client.get("/api/vision/config")
    assert res.status_code == 200
    body = res.json()
    assert body["enrollment_total"] == 24
    assert body["recognition"]["embedding_dim"] == 128
    assert body["landmark_backend"] == "mediapipe"
