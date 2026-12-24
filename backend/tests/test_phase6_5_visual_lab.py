"""Phase 6.5 tests: visual EDA extras, hierarchical clustering, verification, and deterministic findings."""

from __future__ import annotations

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from app.analytics.dataset import ExtractedDataset, build_synthetic_dataset
from app.analytics.research_findings import (
    compute_eda_visual_extras,
    compute_research_findings,
)
from app.analytics.research_lab import compute_research_experiments
from app.main import app


def _empty_ds() -> ExtractedDataset:
    return ExtractedDataset(
        dataset_hash="empty-6-5",
        total_participants=0,
        total_sessions=0,
        total_raw_samples=0,
        metadata_df=pd.DataFrame(),
        raw_metadata_df=pd.DataFrame(),
        valid_matrix=np.empty((0, 128), dtype=np.float32),
        participant_code_to_name={},
        participant_code_to_id={},
    )


def test_empty_dataset_visuals_and_findings() -> None:
    empty = _empty_ds()
    vis = compute_eda_visual_extras(empty)
    assert vis["status"] == "empty"
    assert vis["hierarchical_heatmap"] is None

    findings = compute_research_findings(empty)
    assert findings["status"] == "empty"
    assert findings["findings"] == []


def test_eda_visual_extras_and_dendrogram() -> None:
    ds = build_synthetic_dataset(n_participants=3, sessions_per_participant=2, samples_per_pose=2, seed=42)
    vis = compute_eda_visual_extras(ds)
    assert vis["status"] == "ok"
    assert len(vis["pearson_heatmap"]["labels"]) >= 5
    assert len(vis["spearman_heatmap"]["labels"]) == len(vis["pearson_heatmap"]["labels"])
    hh = vis["hierarchical_heatmap"]
    assert hh is not None
    assert len(hh["ordered_labels"]) == len(hh["ordered_z"])
    assert len(hh["icoord"]) == len(hh["dcoord"])
    assert len(vis["facet_records"]) == ds.n_valid


def test_research_findings_deterministic_and_trend_line() -> None:
    ds = build_synthetic_dataset(n_participants=3, sessions_per_participant=3, samples_per_pose=2, seed=19)
    exps = compute_research_experiments(ds)
    assert exps["experiment_a"]["trend_line"] is not None
    assert len(exps["experiment_a"]["trend_line"]["x"]) == 2

    findings = compute_research_findings(ds)
    assert findings["status"] == "ok"
    categories = {f["category"] for f in findings["findings"]}
    assert {"Dataset", "Data quality", "Dimensionality reduction", "Classification", "Regression", "Verification"}.issubset(categories)
    assert len(findings["limitations"]) >= 3
    assert len(findings["future_improvements"]) >= 3


def test_phase_6_5_api_endpoints() -> None:
    with TestClient(app) as client:
        assert client.get("/api/research-lab/eda-visuals").status_code == 200
        assert client.get("/api/research-lab/verification").status_code == 200
        assert client.get("/api/research-lab/findings").status_code == 200
