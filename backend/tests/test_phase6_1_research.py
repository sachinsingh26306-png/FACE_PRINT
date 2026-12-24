"""Phase 6.1 tests: experimental DB isolation, group photo matching, and Dataset Explorer."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from app.analytics.dataset import build_synthetic_dataset
from app.analytics.explorer import compute_explorer_payload
from app.database.experimental import clone_v1_database_to_experimental, get_experimental_status
from app.database.init_db import init_database
from app.database.models import EnrollmentSession, FaceEmbedding, Participant
from app.database.session import create_sqlite_engine
from app.main import app
from app.vision.group_compare import (
    DEFAULT_GROUP_THRESHOLDS,
    evaluate_group_candidates,
    match_reference_in_group_frame,
)
from app.vision.pipeline import get_vision_pipeline


def _encode_png(img_bgr: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", img_bgr)
    assert ok
    return buf.tobytes()


def test_experimental_db_isolation_and_consented_clone(tmp_path: Path) -> None:
    v1_dir = tmp_path / "v1"
    exp_dir = tmp_path / "exp"
    v1_db = v1_dir / "faceprint.db"
    exp_db = exp_dir / "faceprint.db"

    engine = create_sqlite_engine(v1_db)
    init_database(engine)
    vec = np.ones(128, dtype=np.float32)
    vec /= np.linalg.norm(vec)
    with Session(engine) as s:
        p = Participant(
            display_name="V1 Consent User",
            consent_given=True,
            representative_embedding_blob=vec.tobytes(),
            representative_model_version="2021dec",
            sample_count=1,
        )
        s.add(p)
        s.flush()
        es = EnrollmentSession(
            participant_id=p.id,
            status="completed",
            pose_targets_json="{}",
            pose_counts_json="{}",
            accepted_count=1,
        )
        s.add(es)
        s.flush()
        s.add(
            FaceEmbedding(
                session_id=es.id,
                participant_id=p.id,
                model_name="sface",
                model_version="2021dec",
                embedding_dim=128,
                embedding_blob=vec.tobytes(),
                raw_norm=1.0,
                l2_norm=1.0,
                pose_category="front",
                quality_score=0.9,
            )
        )
        s.commit()
    engine.dispose()

    v1_mtime_before = v1_db.stat().st_mtime_ns
    v1_size_before = v1_db.stat().st_size

    status = get_experimental_status(
        experimental_db_path=exp_db,
        experimental_data_dir=exp_dir,
        stable_v1_db_path=v1_db,
    )
    assert status["isolated_from_v1"] is True
    assert status["can_clone_from_v1"] is True
    assert status["stable_v1"]["participants"] == 1
    assert status["experimental"]["exists"] is False

    # Refuse without explicit consent
    with pytest.raises(ValueError):
        clone_v1_database_to_experimental(
            stable_v1_db_path=v1_db,
            experimental_db_path=exp_db,
            experimental_data_dir=exp_dir,
            confirm_consent=False,
        )

    # Refuse if source == destination
    with pytest.raises(RuntimeError):
        clone_v1_database_to_experimental(
            stable_v1_db_path=v1_db,
            experimental_db_path=v1_db,
            experimental_data_dir=v1_dir,
            confirm_consent=True,
        )

    res = clone_v1_database_to_experimental(
        stable_v1_db_path=v1_db,
        experimental_db_path=exp_db,
        experimental_data_dir=exp_dir,
        confirm_consent=True,
    )
    assert res["cloned"] is True
    assert res["integrity_ok"] is True
    assert res["counts"]["participants"] == 1
    assert res["counts"]["embeddings"] == 1

    # Confirm V1 source file was NEVER modified
    assert v1_db.stat().st_mtime_ns == v1_mtime_before
    assert v1_db.stat().st_size == v1_size_before


def test_group_matching_present_absent_ambiguous_and_uncertain() -> None:
    # Reference present (reliable match with clear margin)
    present = [
        {"face_number": 1, "cosine_similarity": 0.62},
        {"face_number": 2, "cosine_similarity": 0.21},
        {"face_number": 3, "cosine_similarity": 0.14},
    ]
    status, _, matched, uncertain = evaluate_group_candidates(present, DEFAULT_GROUP_THRESHOLDS)
    assert status == "matched"
    assert matched == 1
    assert uncertain == []
    assert [c["status"] for c in present] == ["matched", "other", "other"]

    # Reference absent
    absent = [
        {"face_number": 1, "cosine_similarity": 0.24},
        {"face_number": 2, "cosine_similarity": 0.18},
    ]
    status, _, matched, uncertain = evaluate_group_candidates(absent, DEFAULT_GROUP_THRESHOLDS)
    assert status == "not_found"
    assert matched is None
    assert uncertain == []
    assert all(c["status"] == "other" for c in absent)

    # Ambiguous (two faces above threshold within margin — must NOT force one)
    ambiguous = [
        {"face_number": 1, "cosine_similarity": 0.48},
        {"face_number": 2, "cosine_similarity": 0.45},
        {"face_number": 3, "cosine_similarity": 0.11},
    ]
    status, _, matched, uncertain = evaluate_group_candidates(ambiguous, DEFAULT_GROUP_THRESHOLDS)
    assert status == "ambiguous"
    assert matched is None
    assert uncertain == [1, 2]
    assert [c["status"] for c in ambiguous] == ["uncertain", "uncertain", "other"]

    # Uncertain band [0.30, 0.40)
    unc = [
        {"face_number": 1, "cosine_similarity": 0.35},
        {"face_number": 2, "cosine_similarity": 0.15},
    ]
    status, _, matched, uncertain = evaluate_group_candidates(unc, DEFAULT_GROUP_THRESHOLDS)
    assert status == "uncertain"
    assert matched is None
    assert uncertain == [1]

    # Empty / no faces
    status, _, matched, uncertain = evaluate_group_candidates([], DEFAULT_GROUP_THRESHOLDS)
    assert status == "no_faces"
    assert matched is None
    assert uncertain == []


def test_group_photo_blank_image_and_api_validation() -> None:
    pipeline = get_vision_pipeline()
    pipeline.ensure_loaded()
    blank = np.full((360, 480, 3), 128, dtype=np.uint8)
    ref_vec = np.ones(128, dtype=np.float32)
    ref_vec /= np.linalg.norm(ref_vec)

    res = match_reference_in_group_frame(pipeline, ref_vec, blank)
    assert res["overall_status"] == "no_faces"
    assert res["face_count"] == 0
    assert res["faces"] == []

    with TestClient(app) as client:
        # Missing reference
        r1 = client.post(
            "/api/compare/group",
            files={"group_image": ("g.png", _encode_png(blank), "image/png")},
        )
        assert r1.status_code == 400
        assert r1.json()["error"]["code"] == "missing_reference_input"

        # Invalid/corrupt reference image
        r2 = client.post(
            "/api/compare/group",
            files={
                "reference_image": ("bad.png", b"not-a-real-image-bytes", "image/png"),
                "group_image": ("g.png", _encode_png(blank), "image/png"),
            },
        )
        assert r2.status_code == 400
        assert r2.json()["error"]["code"] == "invalid_image"

        # Blank reference image (no face detected)
        r3 = client.post(
            "/api/compare/group",
            files={
                "reference_image": ("blank.png", _encode_png(blank), "image/png"),
                "group_image": ("g.png", _encode_png(blank), "image/png"),
            },
        )
        assert r3.status_code == 400
        assert r3.json()["error"]["code"] == "no_face_detected"


def test_dataset_explorer_empty_filter_sort_pagination_and_privacy() -> None:
    import pandas as pd

    from app.analytics.dataset import ExtractedDataset

    empty_ds = ExtractedDataset(
        dataset_hash="empty-test",
        total_participants=0,
        total_sessions=0,
        total_raw_samples=0,
        metadata_df=pd.DataFrame(),
        raw_metadata_df=pd.DataFrame(),
        valid_matrix=np.empty((0, 128), dtype=np.float32),
        participant_code_to_name={},
        participant_code_to_id={},
    )
    empty_payload = compute_explorer_payload(empty_ds)
    assert empty_payload["status"] == "empty"
    assert empty_payload["rows"] == []
    assert empty_payload["pagination"]["total_filtered"] == 0

    ds = build_synthetic_dataset(n_participants=3, sessions_per_participant=2, samples_per_pose=2, seed=7)
    # 3 * 2 * 5 * 2 = 60 samples
    full = compute_explorer_payload(ds, page=1, page_size=15, sort_by="quality_score", sort_dir="desc")
    assert full["status"] == "ok"
    assert full["overview"]["participant_count"] == 3
    assert full["overview"]["session_count"] == 6
    assert full["overview"]["valid_sample_count"] == 60
    assert full["pagination"]["total_filtered"] == 60
    assert full["pagination"]["total_pages"] == 4
    assert len(full["rows"]) == 15

    # Verify descending sort order
    qs = [r["quality_score"] for r in full["rows"]]
    assert qs == sorted(qs, reverse=True)

    # Verify filtering by participant & pose
    filtered = compute_explorer_payload(
        ds,
        participant="P02",
        pose="front",
        stats_columns=["quality_score", "sharpness"],
    )
    assert filtered["pagination"]["total_filtered"] == 4  # 2 sessions * 2 samples
    assert all(r["participant_code"] == "P02" and r["pose_category"] == "front" for r in filtered["rows"])
    assert len(filtered["descriptive_stats"]) == 2
    assert filtered["descriptive_stats"][0]["count"] == 4

    # Verify raw embeddings are NEVER exposed
    serialized = str(full)
    assert "embedding_blob" not in serialized
    assert "valid_matrix" not in serialized
    for row in full["rows"]:
        assert all(not isinstance(v, list) for v in row.values())


def test_experimental_status_and_explorer_api() -> None:
    with TestClient(app) as client:
        exp = client.get("/api/database/experimental-status")
        assert exp.status_code == 200
        eb = exp.json()
        assert eb["experimental_mode"] is True
        assert eb["isolated_from_v1"] is True
        assert eb["outside_cloud_sync"] is True
        assert "FACEPRINT-RESEARCH-LAB" in eb["experimental_database_path"]

        explorer = client.get("/api/analytics/explorer?page=1&page_size=10")
        assert explorer.status_code == 200
        body = explorer.json()
        assert body["status"] in ("ok", "empty")
        assert "overview" in body
        assert "columns" in body
        assert "descriptive_stats" in body


def test_real_multiface_group_photo_inference_api() -> None:
    import urllib.request

    url = "https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/lena.jpg"
    req = urllib.request.Request(url, headers={"User-Agent": "FACEPRINT-Test/1.0"})
    raw = urllib.request.urlopen(req, timeout=20).read()
    img = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    flipped = cv2.flip(img, 1)
    # Construct a real 2-face group photograph side-by-side
    group_img = np.hstack([img, flipped])
    _, ref_jpg = cv2.imencode(".jpg", img)
    _, group_jpg = cv2.imencode(".jpg", group_img)

    with TestClient(app) as client:
        res = client.post(
            "/api/compare/group",
            files={
                "reference_image": ("ref.jpg", ref_jpg.tobytes(), "image/jpeg"),
                "group_image": ("group.jpg", group_jpg.tobytes(), "image/jpeg"),
            },
        )
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["face_count"] == 2
    assert body["scored_face_count"] == 2
    assert body["skipped_face_count"] == 0
    assert body["overall_status"] == "ambiguous"  # Both faces are same person -> must NOT force one!
    assert body["matched_face_number"] is None
    assert len(body["uncertain_face_numbers"]) == 2
    for face in body["faces"]:
        assert 0.0 <= face["detection_score"] <= 1.0
        nb = face["normalized_bbox"]
        assert 0.0 <= nb["x"] <= 1.0 and 0.0 <= nb["y"] <= 1.0
        assert 0.0 < nb["width"] <= 1.0 and 0.0 < nb["height"] <= 1.0
        assert np.isfinite(face["cosine_similarity"])
        assert np.isfinite(face["euclidean_distance"])
