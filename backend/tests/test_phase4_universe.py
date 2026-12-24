"""Phase 4 Face Universe backend tests: PCA alignment, clustering maps, neighbors, and privacy."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from app.analytics.cache import AnalyticsCache
from app.analytics.dataset import build_synthetic_dataset, extract_dataset
from app.analytics.universe import compute_sample_neighbors, compute_universe_payload
from app.database.init_db import init_database
from app.database.session import create_sqlite_engine
from app.main import app


def test_universe_empty_dataset(tmp_path: Path) -> None:
    engine = create_sqlite_engine(tmp_path / "empty_u.db")
    try:
        init_database(engine)
        with Session(engine) as db:
            ds = extract_dataset(db)
    finally:
        engine.dispose()

    payload = compute_universe_payload(ds)
    assert payload["status"] == "insufficient_data"
    assert payload["samples"] == []
    assert payload["pca"] is None


def test_universe_low_dimensional_two_samples_no_fake_z() -> None:
    ds = build_synthetic_dataset(n_participants=2, sessions_per_participant=1, samples_per_pose=1)
    # Trim down to exactly 2 valid samples so max PCA components == 2
    ds.metadata_df = ds.metadata_df.iloc[:2].reset_index(drop=True)
    ds.valid_matrix = ds.valid_matrix[:2]
    ds.total_raw_samples = 2

    payload = compute_universe_payload(ds)
    assert payload["status"] == "ok"
    assert payload["pca"]["has_2d"] is True
    assert payload["pca"]["has_3d"] is False
    assert payload["pca"]["variance_3d"] is None
    assert all(s["z"] is None for s in payload["samples"])
    assert payload["clusters"]["available"] is False


def test_universe_sample_id_alignment_and_cluster_maps() -> None:
    ds = build_synthetic_dataset(n_participants=3, sessions_per_participant=2, samples_per_pose=3, seed=7)
    payload = compute_universe_payload(ds)
    assert payload["status"] == "ok"
    assert payload["pca"]["has_3d"] is True
    assert payload["bounds"]["radius"] > 0

    sample_ids = {s["sample_id"] for s in payload["samples"]}
    assert len(sample_ids) == len(payload["samples"]) == ds.n_valid

    # Every cluster map must cover the exact same sample_id set
    km = payload["clusters"]["kmeans"]
    assert km["available"] is True
    for k in km["k_values"]:
        cmap = km["assignments_by_k"][str(k)]
        assert set(cmap.keys()) == sample_ids

    db = payload["clusters"]["dbscan"]
    assert db["available"] is True
    for eps in db["eps_values"]:
        dmap = db["assignments_by_eps"][f"{eps:.2f}"]
        assert set(dmap.keys()) == sample_ids

    agg = payload["clusters"]["agglomerative"]
    assert agg["available"] is True
    for k in agg["k_values"]:
        amap = agg["assignments_by_k"][str(k)]
        assert set(amap.keys()) == sample_ids


def test_universe_neighbors_uses_original_128d_and_excludes_self() -> None:
    ds = build_synthetic_dataset(n_participants=3, sessions_per_participant=1, samples_per_pose=3, seed=11)
    target_id = str(ds.metadata_df.iloc[0]["sample_id"])
    res = compute_sample_neighbors(ds, target_id, k=5)
    assert res is not None
    assert res["ranking_space"] == "128d_cosine_similarity"
    assert len(res["neighbors"]) == 5
    assert all(nb["sample_id"] != target_id for nb in res["neighbors"])

    sims = [nb["cosine_similarity_128d"] for nb in res["neighbors"]]
    assert sims == sorted(sims, reverse=True)
    # Cross-check exact first neighbor cosine against raw matrix
    idx_first = ds.metadata_df.index[ds.metadata_df["sample_id"] == res["neighbors"][0]["sample_id"]][0]
    expected_cos = float(np.clip(np.dot(ds.valid_matrix[0], ds.valid_matrix[idx_first]), -1.0, 1.0))
    assert abs(res["neighbors"][0]["cosine_similarity_128d"] - expected_cos) < 1e-3

    # Missing/deleted sample returns None
    assert compute_sample_neighbors(ds, "DELETED-9999", k=5) is None


def test_universe_cache_invalidation_on_dataset_change() -> None:
    cache = AnalyticsCache(ttl_seconds=60)
    ds1 = build_synthetic_dataset(n_participants=2, sessions_per_participant=1, samples_per_pose=2, seed=1)
    ds2 = build_synthetic_dataset(n_participants=3, sessions_per_participant=1, samples_per_pose=2, seed=2)
    cache.set("universe", ds1.dataset_hash, compute_universe_payload(ds1))
    assert cache.get("universe", ds1.dataset_hash) is not None
    assert cache.get("universe", ds2.dataset_hash) is None


def test_universe_api_endpoints_and_privacy() -> None:
    with TestClient(app) as client:
        res = client.get("/api/analytics/universe")
        assert res.status_code == 200
        text = res.text
        assert "embedding_blob" not in text
        assert "representative_embedding_blob" not in text

        body = res.json()
        assert body["status"] in ("ok", "insufficient_data")

        if body["status"] == "ok" and body["samples"]:
            first_id = body["samples"][0]["sample_id"]
            nb_res = client.get(f"/api/analytics/universe/neighbors/{first_id}?k=5")
            assert nb_res.status_code == 200
            nb_body = nb_res.json()
            assert nb_body["sample_id"] == first_id
            assert len(nb_body["neighbors"]) <= 5
            assert all(n["sample_id"] != first_id for n in nb_body["neighbors"])
            assert "embedding_blob" not in nb_res.text

        missing_res = client.get("/api/analytics/universe/neighbors/NONEXISTENT")
        assert missing_res.status_code == 404
        assert missing_res.json()["error"]["code"] == "sample_not_found"
