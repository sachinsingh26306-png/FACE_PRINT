"""Phase 5 release QA tests: DB backup/recovery, transaction safety, WS origin, and ML eligibility matrix."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session
from starlette.websockets import WebSocketDisconnect

from app.analytics.classification import run_classification_experiments
from app.analytics.dataset import build_synthetic_dataset
from app.analytics.verification import run_verification_evaluation
from app.database.backup import (
    create_database_backup,
    list_database_backups,
    restore_database_backup,
    run_integrity_check,
)
from app.database.init_db import init_database
from app.database.models import Participant
from app.database.session import create_sqlite_engine
from app.main import app


def _make_distribution(counts: list[int], seed: int = 123):
    max_s = max(counts)
    ds = build_synthetic_dataset(
        n_participants=len(counts),
        sessions_per_participant=max_s,
        samples_per_pose=3,
        seed=seed,
    )
    df = ds.metadata_df.copy()
    keep_sessions: set[str] = set()
    for idx, cnt in enumerate(counts, start=1):
        p_code = f"P{idx:02d}"
        p_sess = sorted(df.loc[df["participant_code"] == p_code, "session_code"].unique().tolist())
        keep_sessions.update(p_sess[:cnt])
    mask = df["session_code"].isin(keep_sessions).to_numpy()
    ds.metadata_df = df.loc[mask].reset_index(drop=True)
    ds.raw_metadata_df = ds.metadata_df.copy()
    ds.valid_matrix = ds.valid_matrix[mask]
    ds.total_raw_samples = int(len(ds.metadata_df))
    ds.total_sessions = len(keep_sessions)
    return ds


@pytest.mark.parametrize(
    "counts,expected_status,expected_mode,expected_included,expected_excluded",
    [
        ([1, 1, 1], "insufficient_data", None, [], ["P01", "P02", "P03"]),
        ([2, 1, 3], "ok", "two_session_exploratory", ["P01", "P03"], ["P02"]),
        ([2, 2, 2], "ok", "two_session_exploratory", ["P01", "P02", "P03"], []),
        ([3, 3, 3], "ok", "three_session_independent", ["P01", "P02", "P03"], []),
        ([4, 2, 3], "ok", "two_session_exploratory", ["P01", "P02", "P03"], []),
    ],
)
def test_ml_eligibility_matrix(
    counts: list[int],
    expected_status: str,
    expected_mode: str | None,
    expected_included: list[str],
    expected_excluded: list[str],
) -> None:
    ds = _make_distribution(counts)

    ver = run_verification_evaluation(ds)
    assert ver["status"] == expected_status
    assert ver["included_participants"] == expected_included
    assert [e["participant_code"] for e in ver["excluded_participants"]] == expected_excluded
    if expected_mode is not None:
        assert ver["evaluation_mode"] == expected_mode
        assert ver["genuine_pair_count"] > 0
        assert ver["impostor_pair_count"] > 0
        if expected_mode == "three_session_independent":
            assert ver["independent_test"] is not None
        else:
            assert ver["independent_test"] is None

    clf = run_classification_experiments(ds)
    assert clf["status"] == expected_status
    assert clf["included_participants"] == expected_included
    assert [e["participant_code"] for e in clf["excluded_participants"]] == expected_excluded
    if expected_mode is not None:
        assert clf["evaluation_mode"] == expected_mode
        assert len(clf["models"]) == 5
        assert clf["labels"] == expected_included


def test_sqlite_backup_integrity_rollback_and_confirmed_restore(tmp_path: Path) -> None:
    data_dir = tmp_path / "app_data"
    db_path = data_dir / "faceprint.db"
    engine = create_sqlite_engine(db_path)
    init_database(engine)

    with Session(engine) as session:
        session.add(Participant(display_name="Original User", consent_given=True))
        session.commit()

    # Rollback safety test (interrupted transaction leaves DB untouched)
    with Session(engine) as session:
        session.add(Participant(display_name="Uncommitted User", consent_given=True))
        session.rollback()

    with Session(engine) as session:
        assert session.query(Participant).count() == 1

    # Integrity check
    check = run_integrity_check(db_path)
    assert check["ok"] is True
    assert check["foreign_key_issues"] == []

    # Create backup
    bak = create_database_backup(db_path, data_dir, reason="unit_test")
    assert bak["integrity_ok"] is True
    assert len(list_database_backups(data_dir)) == 1

    # Modify DB, then test unconfirmed restore is REJECTED
    with Session(engine) as session:
        session.add(Participant(display_name="Second User", consent_given=True))
        session.commit()

    with pytest.raises(ValueError):
        restore_database_backup(bak["filename"], db_path, data_dir, confirm=False)

    # Path traversal rejected
    with pytest.raises(ValueError):
        restore_database_backup("../evil.db", db_path, data_dir, confirm=True)

    engine.dispose()

    # Confirmed restore reverts DB cleanly & keeps safety backup
    restored = restore_database_backup(bak["filename"], db_path, data_dir, confirm=True)
    assert restored["integrity_ok"] is True
    assert restored["safety_backup"] is not None

    engine2 = create_sqlite_engine(db_path)
    with Session(engine2) as session:
        assert session.query(Participant).count() == 1
        assert session.query(Participant).first().display_name == "Original User"
    engine2.dispose()


def test_websocket_rejects_disallowed_origin() -> None:
    with TestClient(app) as client:
        with pytest.raises(WebSocketDisconnect) as exc_info:
            with client.websocket_connect(
                "/api/ws/recognize",
                headers={"origin": "http://unauthorized.example"},
            ):
                pass
        assert exc_info.value.code == 4403


def test_database_integrity_api_and_spa_fallback() -> None:
    with TestClient(app) as client:
        res = client.get("/api/database/integrity")
        assert res.status_code == 200
        assert res.json()["ok"] is True

        # Production SPA root served when frontend/dist exists
        spa = client.get("/")
        assert spa.status_code == 200
        assert "Faceprint" in spa.text

        # Unknown /api route still returns structured JSON 404 (not SPA HTML!)
        missing = client.get("/api/nonexistent-endpoint")
        assert missing.status_code == 404
        assert missing.json()["error"]["code"] == "http_404"


def test_enrolled_profiles_cache_and_invalidation(tmp_path: Path) -> None:
    import numpy as np

    from app.services.participant_service import (
        get_cached_enrolled_profiles,
        invalidate_enrolled_profiles_cache,
        try_get_cached_enrolled_profiles,
    )

    db_file = tmp_path / "cache_test.db"
    engine = create_sqlite_engine(db_file)
    init_database(engine)

    vec = np.ones(128, dtype=np.float32)
    vec /= np.linalg.norm(vec)

    invalidate_enrolled_profiles_cache()
    assert try_get_cached_enrolled_profiles(128) is None

    with Session(engine) as session:
        session.add(
            Participant(
                display_name="Cache Person",
                consent_given=True,
                representative_embedding_blob=vec.tobytes(),
                representative_model_version="2021dec",
                sample_count=1,
            )
        )
        session.commit()

        loaded = get_cached_enrolled_profiles(session, expected_dim=128)
        assert len(loaded) == 1
        assert loaded[0].display_name == "Cache Person"

        # Subsequent lookup hits memory without touching DB
        cached = try_get_cached_enrolled_profiles(128)
        assert cached is not None and len(cached) == 1

    invalidate_enrolled_profiles_cache()
    assert try_get_cached_enrolled_profiles(128) is None
    engine.dispose()


def test_model_service_reuses_prewarmed_pipeline() -> None:
    from app.services.model_service import invalidate_model_status_cache, verify_all_models
    from app.vision.pipeline import get_loaded_model_keys, get_vision_pipeline

    pipeline = get_vision_pipeline()
    pipeline.ensure_loaded()
    loaded = get_loaded_model_keys()
    assert {"yunet", "sface", "face_landmarker"}.issubset(loaded)

    invalidate_model_status_cache()
    status = verify_all_models(force_refresh=True)
    assert status.all_ready is True
    for item in status.models:
        assert item.opencv_load_status == "loaded"
