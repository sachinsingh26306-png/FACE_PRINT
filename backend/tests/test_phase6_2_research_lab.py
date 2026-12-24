"""Phase 6.2 tests: cleaning, reversible preprocessing, Pandas ops, EDA, and guided experiments."""

from __future__ import annotations

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from app.analytics.dataset import ExtractedDataset, build_synthetic_dataset
from app.analytics.research_lab import (
    apply_preprocessing_pipeline,
    compute_cleaning_diagnostics,
    compute_eda_exploration,
    compute_research_experiments,
    run_pandas_operation,
)
from app.main import app


def _empty_dataset() -> ExtractedDataset:
    return ExtractedDataset(
        dataset_hash="empty-6-2",
        total_participants=0,
        total_sessions=0,
        total_raw_samples=0,
        metadata_df=pd.DataFrame(),
        raw_metadata_df=pd.DataFrame(),
        valid_matrix=np.empty((0, 128), dtype=np.float32),
        participant_code_to_name={},
        participant_code_to_id={},
    )


def test_empty_dataset_handled_across_phase_6_2() -> None:
    empty = _empty_dataset()
    assert compute_cleaning_diagnostics(empty)["status"] == "empty"
    assert apply_preprocessing_pipeline(empty, [])["status"] == "empty"
    assert run_pandas_operation(empty, operation="groupby_agg")["status"] == "empty"
    assert compute_eda_exploration(empty)["status"] == "empty"
    assert compute_research_experiments(empty)["status"] == "insufficient_data"


def test_missing_values_outliers_constant_features_and_undo() -> None:
    ds = build_synthetic_dataset(n_participants=2, sessions_per_participant=2, samples_per_pose=2, seed=11)
    # Inject NaN, a clear outlier, and a constant feature
    ds.metadata_df.loc[0, "brightness"] = np.nan
    ds.metadata_df.loc[1, "sharpness"] = 9999.0
    ds.metadata_df["contrast"] = 42.0  # constant
    orig_brightness_nulls = int(ds.metadata_df["brightness"].isna().sum())
    assert orig_brightness_nulls == 1

    # Outlier detection (IQR)
    diag = compute_cleaning_diagnostics(ds, outlier_feature="sharpness", outlier_method="iqr", outlier_threshold=1.5)
    assert diag["outliers"]["flagged_count"] >= 1
    assert any(s["sample_id"] == ds.metadata_df.loc[1, "sample_id"] for s in diag["outliers"]["flagged_samples"])

    # Min-Max & Z-score on constant feature must NOT produce NaN/Inf
    const_res = apply_preprocessing_pipeline(
        ds,
        [{"type": "transform_feature", "feature": "contrast", "method": "zscore"}],
        preview_feature="contrast",
    )
    assert const_res["transformed_stats"]["mean"] == 0.0
    assert any("Constant" in w for w in const_res["warnings"])

    # Reversible pipeline: impute median -> drop outliers -> minmax brightness
    ops = [
        {"type": "impute_missing", "feature": "brightness", "strategy": "median"},
        {"type": "drop_outliers", "feature": "sharpness", "method": "iqr", "threshold": 1.5},
        {"type": "transform_feature", "feature": "brightness", "method": "minmax"},
    ]
    full_res = apply_preprocessing_pipeline(ds, ops, preview_feature="brightness")
    assert full_res["working_row_count"] < full_res["original_row_count"]
    assert full_res["transformed_stats"]["missing"] == 0
    assert full_res["transformed_stats"]["min"] == 0.0
    assert full_res["transformed_stats"]["max"] == 1.0
    assert full_res["formula"] is not None

    # Undo (remove last op) restores unscaled brightness stats
    undo_res = apply_preprocessing_pipeline(ds, ops[:-1], preview_feature="brightness")
    assert undo_res["transformed_stats"]["max"] > 1.0

    # Original dataset MUST remain completely untouched
    assert int(ds.metadata_df["brightness"].isna().sum()) == 1
    assert float(ds.metadata_df.loc[1, "sharpness"]) == 9999.0


def test_protected_identifiers_cannot_be_transformed() -> None:
    ds = build_synthetic_dataset(n_participants=2, sessions_per_participant=2, samples_per_pose=1, seed=5)
    res = apply_preprocessing_pipeline(
        ds,
        [{"type": "transform_feature", "feature": "participant_code", "method": "minmax"}],
    )
    assert any("protected" in w.lower() for w in res["warnings"])


def test_pandas_operations_suite() -> None:
    ds = build_synthetic_dataset(n_participants=2, sessions_per_participant=2, samples_per_pose=2, seed=3)
    for op in (
        "select_columns",
        "filter_rows",
        "sort_rows",
        "groupby_agg",
        "rank_samples",
        "pivot_table",
        "melt_table",
        "merge_metadata",
    ):
        res = run_pandas_operation(ds, operation=op)
        assert res["status"] == "ok", f"Pandas op failed: {op}"
        assert len(res["columns"]) > 0
        assert len(res["rows"]) > 0


def test_eda_statistics_and_correlations() -> None:
    ds = build_synthetic_dataset(n_participants=3, sessions_per_participant=2, samples_per_pose=2, seed=9)
    eda = compute_eda_exploration(ds, x_feature="sharpness", y_feature="quality_score", group_by="pose_category")
    assert eda["status"] == "ok"
    assert eda["x_stats"]["count"] == ds.n_valid
    assert eda["x_stats"]["variance"] is not None
    assert eda["x_stats"]["skewness"] is not None
    assert eda["pearson"]["r"] is not None
    assert eda["spearman"]["r"] is not None
    assert len(eda["density"]["x"]) == 60
    assert len(eda["groups"]) == 5


def test_guided_experiments_session_independence_and_insufficient_data() -> None:
    # Single session per participant MUST be reported insufficient
    single = build_synthetic_dataset(n_participants=3, sessions_per_participant=1, samples_per_pose=2, seed=1)
    res_single = compute_research_experiments(single)
    assert res_single["status"] == "insufficient_data"

    # Multi-session dataset runs both experiments with leave-one-session-out templates
    multi = build_synthetic_dataset(n_participants=3, sessions_per_participant=2, samples_per_pose=2, seed=2)
    res = compute_research_experiments(multi)
    assert res["status"] == "ok"
    assert res["experiment_a"]["status"] == "ok"
    assert res["experiment_a"]["sample_count"] == multi.n_valid
    assert len(res["experiment_a"]["observations"]) >= 1
    assert res["experiment_b"]["status"] == "ok"
    assert len(res["experiment_b"]["pose_stats"]) == 5


def test_phase_6_2_api_endpoints() -> None:
    with TestClient(app) as client:
        assert client.get("/api/research-lab/diagnostics").status_code == 200
        assert client.post("/api/research-lab/preprocess/preview", json={"operations": []}).status_code == 200
        assert client.post("/api/research-lab/pandas-demo", json={"operation": "groupby_agg"}).status_code == 200
        assert client.get("/api/research-lab/eda").status_code == 200
        assert client.get("/api/research-lab/experiments").status_code == 200
