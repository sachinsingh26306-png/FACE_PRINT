"""Phase 3 comprehensive analytics, ML, verification, and caching tests.

All tests run on isolated synthetic datasets or temporary SQLite databases.
Real participant records in %LOCALAPPDATA%\\FACEPRINT\\faceprint.db are NEVER modified.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from app.analytics.cache import AnalyticsCache
from app.analytics.classification import run_classification_experiments
from app.analytics.clustering import compute_clustering_analysis
from app.analytics.dataset import build_synthetic_dataset, extract_dataset
from app.analytics.eda import (
    compute_correlations,
    compute_data_quality,
    compute_dataset_summary,
    compute_descriptive_stats,
)
from app.analytics.features import compute_engineered_features
from app.analytics.recommendations import compute_similarity_recommendations
from app.analytics.reduction import compute_pca_projection
from app.analytics.verification import run_verification_evaluation
from app.database.init_db import init_database
from app.database.models import EnrollmentSession, FaceEmbedding, Participant
from app.database.session import create_sqlite_engine
from app.main import app


def test_empty_dataset_handled_gracefully(tmp_path: Path) -> None:
    engine = create_sqlite_engine(tmp_path / "empty.db")
    try:
        init_database(engine)
        with Session(engine) as db:
            ds = extract_dataset(db)
    finally:
        engine.dispose()

    assert ds.n_valid == 0
    assert compute_dataset_summary(ds)["readiness"]["pca_2d"] is False
    assert compute_data_quality(ds)["valid_samples"] == 0
    assert compute_pca_projection(ds)["status"] == "insufficient_data"
    assert compute_clustering_analysis(ds)["status"] == "insufficient_data"
    assert run_classification_experiments(ds)["status"] == "insufficient_data"
    assert run_verification_evaluation(ds)["status"] == "insufficient_data"
    assert compute_similarity_recommendations(ds)["status"] == "insufficient_data"


def test_invalid_vectors_and_duplicates_detected_without_deletion(tmp_path: Path) -> None:
    engine = create_sqlite_engine(tmp_path / "dirty.db")
    try:
        init_database(engine)
        rng = np.random.default_rng(1)
        valid_vec = rng.normal(size=128).astype(np.float32)
        valid_vec /= np.linalg.norm(valid_vec)

        with Session(engine) as db:
            p = Participant(display_name="Synth", consent_given=True)
            db.add(p)
            db.flush()
            s = EnrollmentSession(
                participant_id=p.id, status="completed",
                pose_targets_json="{}", pose_counts_json="{}",
            )
            db.add(s)
            db.flush()

            # 2 exact duplicate valid vectors
            for _ in range(2):
                db.add(FaceEmbedding(
                    participant_id=p.id, session_id=s.id, model_version="2021dec",
                    embedding_dim=128, embedding_blob=valid_vec.tobytes(), pose_category="front",
                ))
            # 1 NaN vector
            nan_vec = valid_vec.copy()
            nan_vec[0] = np.nan
            db.add(FaceEmbedding(
                participant_id=p.id, session_id=s.id, model_version="2021dec",
                embedding_dim=128, embedding_blob=nan_vec.tobytes(), pose_category="front",
            ))
            # 1 wrong-dim vector
            db.add(FaceEmbedding(
                participant_id=p.id, session_id=s.id, model_version="2021dec",
                embedding_dim=64, embedding_blob=np.ones(64, dtype=np.float32).tobytes(), pose_category="front",
            ))
            # 1 zero vector
            db.add(FaceEmbedding(
                participant_id=p.id, session_id=s.id, model_version="2021dec",
                embedding_dim=128, embedding_blob=np.zeros(128, dtype=np.float32).tobytes(), pose_category="front",
            ))
            db.commit()

            ds = extract_dataset(db)
            # Original 5 rows must remain untouched in DB
            assert db.query(FaceEmbedding).count() == 5
    finally:
        engine.dispose()

    assert ds.total_raw_samples == 5
    assert ds.n_valid == 2
    assert ds.excluded_count == 3
    assert ds.excluded_reasons["non_finite_values"] == 1
    assert ds.excluded_reasons["wrong_dimension"] == 1
    assert ds.excluded_reasons["zero_norm_vector"] == 1
    assert ds.duplicate_exact_count == 1


def test_single_participant_insufficient_for_classification_and_recs() -> None:
    ds = build_synthetic_dataset(n_participants=1, sessions_per_participant=2, samples_per_pose=2)
    assert run_classification_experiments(ds)["status"] == "insufficient_data"
    assert run_verification_evaluation(ds)["status"] == "insufficient_data"
    assert compute_similarity_recommendations(ds)["status"] == "insufficient_data"
    # PCA and clustering still work on valid vectors
    assert compute_pca_projection(ds)["status"] == "ok"
    assert compute_clustering_analysis(ds)["status"] == "ok"


def test_single_session_per_participant_requires_more_sessions() -> None:
    ds = build_synthetic_dataset(n_participants=2, sessions_per_participant=1, samples_per_pose=4)
    assert compute_similarity_recommendations(ds)["status"] == "ok"
    assert run_classification_experiments(ds)["status"] == "insufficient_data"
    assert run_verification_evaluation(ds)["status"] == "insufficient_data"


def test_full_pipeline_on_multi_session_synthetic_dataset() -> None:
    ds = build_synthetic_dataset(n_participants=4, sessions_per_participant=3, samples_per_pose=3, seed=42)

    # EDA & correlations
    summary = compute_dataset_summary(ds)
    assert summary["readiness"]["full_train_val_test"] is True
    stats = compute_descriptive_stats(ds)
    assert "quality_score" in stats["features"]
    corr_p = compute_correlations(ds, method="pearson")
    corr_s = compute_correlations(ds, method="spearman")
    assert len(corr_p["matrix"]) == len(corr_p["features"])
    assert len(corr_s["matrix"]) == len(corr_s["features"])

    # Engineered features
    feats = compute_engineered_features(ds)
    assert feats["status"] == "ok"
    assert feats["within_participant"]["P01"]["mean_session_cosine_drift"] is not None

    # PCA dimensionality & variance
    pca = compute_pca_projection(ds, include_tsne=False)
    assert pca["status"] == "ok"
    assert pca["has_3d"] is True
    assert len(pca["points"]) == ds.n_valid
    assert pca["cumulative_variance"][-1] <= 1.0001
    assert pca["components_for_90_pct"] <= pca["components_for_95_pct"]

    # Clustering
    clust = compute_clustering_analysis(ds)
    assert clust["status"] == "ok"
    assert clust["kmeans"]["best"] is not None
    assert clust["dbscan"]["best"] is not None
    assert clust["agglomerative"]["best"] is not None

    # Session-aware classification (zero frame leakage)
    clf = run_classification_experiments(ds)
    assert clf["status"] == "ok"
    assert clf["split_strategy"] == "session_train_val_test"
    assert clf["train_samples"] + clf["val_samples"] + clf["test_samples"] == ds.n_valid
    assert len(clf["models"]) == 5
    for m in clf["models"]:
        cm = np.array(m["confusion_matrix"])
        assert cm.shape == (4, 4)
        assert int(cm.sum()) == clf["test_samples"]

    # Cross-session verification
    ver = run_verification_evaluation(ds)
    assert ver["status"] == "ok"
    assert ver["genuine_pair_count"] > 0
    assert ver["impostor_pair_count"] > 0
    assert 0.5 <= ver["roc_auc"] <= 1.0
    assert 0.0 <= ver["eer"] <= 1.0

    # Similarity recommendations (self-match excluded!)
    recs = compute_similarity_recommendations(ds, top_k=3)
    assert recs["status"] == "ok"
    for p_code, items in recs["recommendations"].items():
        assert all(item["participant_code"] != p_code for item in items)
        assert len(items) == 3


def test_mixed_session_distribution_2_1_3_includes_eligible_and_excludes_p02() -> None:
    """Regression test for exact real session distribution [P01: 2, P02: 1, P03: 3]."""
    ds = build_synthetic_dataset(n_participants=3, sessions_per_participant=3, samples_per_pose=4, seed=99)
    df = ds.metadata_df.copy()

    # Keep exactly 2 sessions for P01, 1 session for P02, and 3 sessions for P03
    keep_sessions: set[str] = set()
    for p_code, target_count in (("P01", 2), ("P02", 1), ("P03", 3)):
        p_sess = sorted(df.loc[df["participant_code"] == p_code, "session_code"].unique().tolist())
        keep_sessions.update(p_sess[:target_count])

    keep_mask = df["session_code"].isin(keep_sessions).to_numpy()
    ds.metadata_df = df.loc[keep_mask].reset_index(drop=True)
    ds.raw_metadata_df = ds.metadata_df.copy()
    ds.valid_matrix = ds.valid_matrix[keep_mask]
    ds.total_raw_samples = int(len(ds.metadata_df))
    ds.total_sessions = len(keep_sessions)

    assert ds.sessions_per_participant == {"P01": 2, "P02": 1, "P03": 3}

    summary = compute_dataset_summary(ds)
    assert summary["readiness"]["verification"] is True
    assert summary["readiness"]["classification"] is True
    assert summary["readiness"]["full_train_val_test"] is False
    assert summary["cross_session_eligible_participants"] == ["P01", "P03"]
    assert [e["participant_code"] for e in summary["cross_session_excluded_participants"]] == ["P02"]

    ver = run_verification_evaluation(ds)
    assert ver["status"] == "ok"
    assert ver["evaluation_mode"] == "two_session_exploratory"
    assert ver["included_participants"] == ["P01", "P03"]
    assert [e["participant_code"] for e in ver["excluded_participants"]] == ["P02"]
    assert ver["independent_test"] is None
    assert ver["genuine_pair_count"] > 0
    assert ver["impostor_pair_count"] > 0
    assert 0.5 <= ver["roc_auc"] <= 1.0

    clf = run_classification_experiments(ds)
    assert clf["status"] == "ok"
    assert clf["evaluation_mode"] == "two_session_exploratory"
    assert clf["split_strategy"] == "session_train_test"
    assert clf["included_participants"] == ["P01", "P03"]
    assert [e["participant_code"] for e in clf["excluded_participants"]] == ["P02"]
    assert clf["labels"] == ["P01", "P03"]
    assert clf["val_samples"] == 0
    assert clf["train_samples"] + clf["test_samples"] == int(
        ds.metadata_df["participant_code"].isin(["P01", "P03"]).sum()
    )
    for model in clf["models"]:
        cm = np.array(model["confusion_matrix"])
        assert cm.shape == (2, 2)
        assert int(cm.sum()) == clf["test_samples"]


def test_mixed_session_distribution_3_1_3_runs_independent_calibration() -> None:
    """When >= 2 eligible participants have >= 3 sessions, run held-out calibration -> test."""
    ds = build_synthetic_dataset(n_participants=3, sessions_per_participant=3, samples_per_pose=3, seed=77)
    df = ds.metadata_df.copy()
    p2_sess = sorted(df.loc[df["participant_code"] == "P02", "session_code"].unique().tolist())
    keep_mask = (~df["session_code"].isin(p2_sess[1:])).to_numpy()
    ds.metadata_df = df.loc[keep_mask].reset_index(drop=True)
    ds.raw_metadata_df = ds.metadata_df.copy()
    ds.valid_matrix = ds.valid_matrix[keep_mask]
    ds.total_raw_samples = int(len(ds.metadata_df))

    assert ds.sessions_per_participant == {"P01": 3, "P02": 1, "P03": 3}

    ver = run_verification_evaluation(ds)
    assert ver["status"] == "ok"
    assert ver["evaluation_mode"] == "three_session_independent"
    assert ver["included_participants"] == ["P01", "P03"]
    assert [e["participant_code"] for e in ver["excluded_participants"]] == ["P02"]
    assert ver["independent_test"] is not None

    clf = run_classification_experiments(ds)
    assert clf["status"] == "ok"
    assert clf["evaluation_mode"] == "three_session_independent"
    assert clf["split_strategy"] == "session_train_val_test"
    assert clf["val_samples"] > 0


def test_analytics_cache_invalidation() -> None:
    cache = AnalyticsCache(ttl_seconds=60)
    cache.set("summary", "hash-1", {"ok": True})
    assert cache.get("summary", "hash-1") == {"ok": True}
    # Different dataset hash automatically invalidates
    assert cache.get("summary", "hash-2") is None
    cache.invalidate_all()
    assert cache.get("summary", "hash-1") is None


def test_analytics_api_endpoints_never_expose_raw_embeddings() -> None:
    with TestClient(app) as client:
        for path in (
            "/api/analytics/summary",
            "/api/analytics/quality",
            "/api/analytics/eda",
            "/api/analytics/correlations?method=pearson",
            "/api/analytics/features",
            "/api/analytics/pca",
            "/api/analytics/clustering",
            "/api/analytics/classification",
            "/api/analytics/verification",
            "/api/analytics/recommendations",
        ):
            res = client.get(path)
            assert res.status_code == 200, f"Failed {path}: {res.text}"
            text = res.text
            assert "embedding_blob" not in text
            assert "representative_embedding_blob" not in text

        run_res = client.post("/api/analytics/run")
        assert run_res.status_code == 200
        assert run_res.json()["status"] == "completed"
