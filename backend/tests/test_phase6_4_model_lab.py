"""Phase 6.4 tests: session-aware classification, regression, leakage prevention, and history."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.analytics.dataset import build_synthetic_dataset
from app.analytics.model_lab import (
    append_experiment_history,
    compare_classification_models,
    compare_regression_models,
    compute_dataset_readiness,
    invalidate_model_lab_cache,
    predict_with_experimental_classifier,
    read_experiment_history,
    run_regression_experiment,
    train_classification_experiment,
)
from app.main import app


def test_readiness_and_insufficient_sessions() -> None:
    single = build_synthetic_dataset(n_participants=3, sessions_per_participant=1, samples_per_pose=2, seed=1)
    r1 = compute_dataset_readiness(single)
    assert r1["eligible_for_classification_2s"] == []
    assert r1["regression_available"] is False

    res = train_classification_experiment(single, algorithm="svm")
    assert res["status"] == "insufficient_data"

    reg = run_regression_experiment(single, algorithm="ridge")
    assert reg["status"] == "insufficient_data"


def test_all_classification_models_and_session_splits() -> None:
    ds = build_synthetic_dataset(n_participants=3, sessions_per_participant=3, samples_per_pose=2, seed=42)
    cmp_res = compare_classification_models(
        ds,
        scaler="standard",
        feature_selection="variance_threshold",
        dr_method="pca",
        n_components=8,
        random_seed=42,
    )
    assert cmp_res["status"] == "ok"
    assert cmp_res["strategy"] == "three_session_independent"
    assert cmp_res["split_counts"]["train_samples"] == 30
    assert cmp_res["split_counts"]["val_samples"] == 30
    assert cmp_res["split_counts"]["test_samples"] == 30
    names = {m["algorithm"] for m in cmp_res["models"]}
    assert names == {"knn", "logistic_regression", "svm", "decision_tree", "random_forest", "cosine_centroid"}

    # Reproducibility check
    r_a = train_classification_experiment(ds, algorithm="random_forest", random_seed=7)
    r_b = train_classification_experiment(ds, algorithm="random_forest", random_seed=7)
    assert r_a["test_accuracy"] == r_b["test_accuracy"]
    assert r_a["macro_f1"] == r_b["macro_f1"]


def test_tsne_rejected_and_invalid_algorithm_rejected() -> None:
    ds = build_synthetic_dataset(n_participants=3, sessions_per_participant=2, samples_per_pose=2, seed=5)
    with pytest.raises(ValueError):
        train_classification_experiment(ds, algorithm="svm", dr_method="tsne")
    with pytest.raises(ValueError):
        train_classification_experiment(ds, algorithm="not_a_model")


def test_prediction_demo_and_cache_invalidation() -> None:
    ds = build_synthetic_dataset(n_participants=3, sessions_per_participant=2, samples_per_pose=2, seed=9)
    trained = train_classification_experiment(ds, algorithm="cosine_centroid")
    assert trained["status"] == "ok"

    pred = predict_with_experimental_classifier(trained["experiment_id"], ds.valid_matrix[0], ds.dataset_hash)
    assert pred["predicted_class"] in {"P01", "P02", "P03"}
    assert pred["decision_score"] is not None

    # Stale hash must raise
    with pytest.raises(ValueError):
        predict_with_experimental_classifier(trained["experiment_id"], ds.valid_matrix[0], "stale-hash")

    invalidate_model_lab_cache()
    with pytest.raises(ValueError):
        predict_with_experimental_classifier(trained["experiment_id"], ds.valid_matrix[0], ds.dataset_hash)


def test_regression_models_and_insufficient_data() -> None:
    two_s = build_synthetic_dataset(n_participants=3, sessions_per_participant=2, samples_per_pose=2, seed=3)
    assert run_regression_experiment(two_s, algorithm="ridge")["status"] == "insufficient_data"

    three_s = build_synthetic_dataset(n_participants=3, sessions_per_participant=3, samples_per_pose=2, seed=3)
    cmp_reg = compare_regression_models(three_s, alpha=1.0)
    assert cmp_reg["status"] == "ok"
    assert {m["algorithm"] for m in cmp_reg["models"]} == {"mean_baseline", "linear_regression", "ridge", "lasso"}
    for m in cmp_reg["models"]:
        assert m["mae"] >= 0.0
        assert m["rmse"] >= 0.0
        assert np.isfinite(m["r2"])


def test_experiment_history_persistence_and_staleness(tmp_path: Path) -> None:
    append_experiment_history(
        tmp_path,
        {
            "experiment_id": "cls-test01",
            "dataset_hash": "hash-a",
            "mode": "classification",
            "algorithm": "svm",
            "strategy": "two_session_exploratory",
            "test_accuracy": 0.95,
            "macro_f1": 0.95,
            "train_duration_ms": 12.3,
        },
    )
    fresh = read_experiment_history(tmp_path, "hash-a")
    assert len(fresh) == 1 and fresh[0]["stale"] is False
    stale = read_experiment_history(tmp_path, "hash-b")
    assert stale[0]["stale"] is True


def test_phase_6_4_api_endpoints() -> None:
    with TestClient(app) as client:
        assert client.get("/api/model-lab/readiness").status_code == 200
        assert client.get("/api/model-lab/history").status_code == 200
        assert client.post("/api/model-lab/train/classification", json={"algorithm": "svm"}).status_code == 200
        assert client.post("/api/model-lab/compare/classification", json={}).status_code == 200
        assert client.post("/api/model-lab/train/regression", json={"algorithm": "ridge"}).status_code == 200
