"""Phase 6.3 tests: feature engineering, selection, interactions, PCA, LDA, SVD, t-SNE, config."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.analytics.dataset import ExtractedDataset, build_synthetic_dataset
from app.analytics.feature_lab import (
    compare_dr_algorithms,
    compute_feature_extraction_overview,
    compute_feature_selection,
    compute_interaction_features,
    load_pipeline_config,
    run_dimensionality_reduction,
    save_pipeline_config,
)
from app.main import app


def _empty_ds() -> ExtractedDataset:
    return ExtractedDataset(
        dataset_hash="empty-6-3",
        total_participants=0,
        total_sessions=0,
        total_raw_samples=0,
        metadata_df=pd.DataFrame(),
        raw_metadata_df=pd.DataFrame(),
        valid_matrix=np.empty((0, 128), dtype=np.float32),
        participant_code_to_name={},
        participant_code_to_id={},
    )


def test_empty_dataset_handled_safely() -> None:
    empty = _empty_ds()
    assert compute_feature_extraction_overview(empty)["status"] == "empty"
    assert compute_feature_selection(empty)["status"] == "empty"
    assert compute_interaction_features(empty)["status"] == "empty"
    assert run_dimensionality_reduction(empty, algorithm="pca")["status"] == "empty"
    assert compare_dr_algorithms(empty)["status"] == "empty"


def test_feature_selection_and_identifier_blocking() -> None:
    ds = build_synthetic_dataset(n_participants=3, sessions_per_participant=2, samples_per_pose=2, seed=10)

    # Manual selection blocks protected IDs
    man = compute_feature_selection(
        ds,
        method="manual",
        manual_features=["brightness", "sharpness", "participant_code", "session_code"],
    )
    assert man["selected_features"] == ["brightness", "sharpness"]
    assert set(man["rejected_identifier_inputs"]) == {"participant_code", "session_code"}

    # Variance threshold
    vt = compute_feature_selection(ds, method="variance_threshold", variance_threshold=1.0)
    assert vt["supervised"] is False
    assert vt["selected_count"] < vt["original_count"]

    # Correlation redundancy
    corr = compute_feature_selection(ds, method="correlation_redundancy", correlation_threshold=0.8)
    assert corr["supervised"] is False
    assert corr["selected_count"] <= corr["original_count"]

    # Supervised ANOVA F-score
    anova = compute_feature_selection(ds, method="anova_f", top_k=4)
    assert anova["supervised"] is True
    assert anova["selected_count"] == 4

    # Invalid method raises ValueError
    with pytest.raises(ValueError):
        compute_feature_selection(ds, method="bogus_method")


def test_interaction_features_math() -> None:
    ds = build_synthetic_dataset(n_participants=2, sessions_per_participant=2, samples_per_pose=1, seed=4)
    res = compute_interaction_features(ds)
    assert res["status"] == "ok"
    keys = {f["key"] for f in res["features"]}
    assert keys == {"head_orientation_magnitude", "brightness_x_contrast", "combined_pose_deviation"}
    first = res["preview_rows"][0]
    row0 = ds.metadata_df.iloc[0]
    expected_mag = float(np.sqrt(row0["yaw"] ** 2 + row0["pitch"] ** 2))
    assert abs(first["head_orientation_magnitude"] - expected_mag) < 0.05


def test_pca_lda_svd_tsne_numerical_correctness() -> None:
    ds = build_synthetic_dataset(n_participants=3, sessions_per_participant=2, samples_per_pose=2, seed=42)
    orig_copy = ds.valid_matrix.copy()

    # PCA explained variance & reconstruction error monotonicity
    p2 = run_dimensionality_reduction(ds, algorithm="pca", n_components=2)
    p10 = run_dimensionality_reduction(ds, algorithm="pca", n_components=10)
    assert p2["status"] == "ok" and p10["status"] == "ok"
    assert p10["explained_variance_sum"] >= p2["explained_variance_sum"]
    assert p10["reconstruction_error"] <= p2["reconstruction_error"]

    # LDA respects min(features, classes - 1) = 2 for 3 participants
    lda = run_dimensionality_reduction(ds, algorithm="lda", n_components=5)
    assert lda["status"] == "ok"
    assert lda["supervised"] is True
    assert lda["max_valid_components"] == 2
    assert lda["output_dims"] == 2

    # SVD returns singular values, energy ratio, and reconstruction error
    svd = run_dimensionality_reduction(ds, algorithm="svd", n_components=4)
    assert svd["status"] == "ok"
    assert svd["supervised"] is False
    assert svd["output_dims"] == 4
    assert 0.0 < svd["squared_energy_ratio"] <= 1.0
    assert svd["reconstruction_error"] >= 0.0

    # t-SNE never invents explained variance and validates perplexity safely
    tsne = run_dimensionality_reduction(ds, algorithm="tsne", n_components=2, perplexity=10.0, random_state=42)
    assert tsne["status"] == "ok"
    assert tsne["explained_variance_sum"] is None
    assert tsne["reconstruction_error"] is None
    assert len(tsne["points"]) == ds.n_valid

    # Original 128-D embeddings NEVER mutated
    assert np.array_equal(ds.valid_matrix, orig_copy)


def test_lda_single_class_and_tsne_small_dataset() -> None:
    one_cls = build_synthetic_dataset(n_participants=1, sessions_per_participant=2, samples_per_pose=1, seed=1)
    lda = run_dimensionality_reduction(one_cls, algorithm="lda", n_components=2)
    assert lda["status"] == "insufficient_data"

    tiny = build_synthetic_dataset(n_participants=1, sessions_per_participant=1, samples_per_pose=1, seed=1)
    assert tiny.n_valid == 5
    tsne = run_dimensionality_reduction(tiny, algorithm="tsne", n_components=2, perplexity=10.0)
    assert tsne["status"] == "insufficient_data"


def test_algorithm_comparison_and_pipeline_config(tmp_path: Path) -> None:
    ds = build_synthetic_dataset(n_participants=3, sessions_per_participant=2, samples_per_pose=2, seed=7)
    cmp_res = compare_dr_algorithms(ds, n_components=2, perplexity=10.0, random_state=42)
    assert cmp_res["status"] == "ok"
    assert {r["algorithm"] for r in cmp_res["rows"]} == {"PCA", "LDA", "SVD", "TSNE"}

    saved = save_pipeline_config(
        tmp_path,
        {
            "dataset_version": ds.dataset_hash,
            "feature_selection_method": "correlation_redundancy",
            "preprocessing_method": "zscore",
            "dr_method": "svd",
            "n_components": 5,
            "random_seed": 7,
        },
    )
    loaded = load_pipeline_config(tmp_path)
    assert loaded == saved


def test_phase_6_3_api_endpoints() -> None:
    with TestClient(app) as client:
        assert client.get("/api/feature-lab/extraction").status_code == 200
        assert client.post("/api/feature-lab/selection", json={"method": "variance_threshold"}).status_code == 200
        assert client.get("/api/feature-lab/interactions").status_code == 200
        assert client.post("/api/feature-lab/reduce", json={"algorithm": "pca", "n_components": 3}).status_code == 200
        assert client.get("/api/feature-lab/compare?n_components=2&perplexity=10").status_code == 200
        assert client.get("/api/feature-lab/pipeline-config").status_code == 200
