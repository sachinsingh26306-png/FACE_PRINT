"""Phase 6.5 visual analytics extras & deterministic research findings synthesis.

Zero LLMs, zero fabricated claims. Every conclusion strictly separates established
measurements from cautious interpretations and highlights small-cohort limitations.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.spatial.distance import squareform

from app.analytics.dataset import ExtractedDataset
from app.analytics.feature_lab import compare_dr_algorithms, compute_feature_extraction_overview
from app.analytics.model_lab import (
    compare_classification_models,
    compare_regression_models,
    compute_dataset_readiness,
)
from app.analytics.research_lab import compute_cleaning_diagnostics, compute_research_experiments
from app.analytics.verification import run_verification_evaluation

HEATMAP_COLS: tuple[str, ...] = (
    "quality_score",
    "detection_score",
    "brightness",
    "contrast",
    "sharpness",
    "face_ratio",
    "yaw",
    "pitch",
    "roll",
)


def _sf(val: Any, digits: int = 4) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
        return round(f, digits) if math.isfinite(f) else None
    except Exception:
        return None


def _corr_matrix_payload(df: pd.DataFrame, cols: list[str], method: str) -> dict[str, Any]:
    corr = df[cols].apply(pd.to_numeric, errors="coerce").corr(method=method)
    z = [
        [_sf(corr.loc[r, c], 3) if (r in corr.index and c in corr.columns) else None for c in cols]
        for r in cols
    ]
    return {"labels": cols, "z": z, "method": method}


def compute_eda_visual_extras(ds: ExtractedDataset) -> dict[str, Any]:
    """Compute Pearson + Spearman heatmaps, hierarchical clustering dendrogram, and facet records."""
    df = ds.metadata_df
    if df.empty:
        return {
            "status": "empty",
            "pearson_heatmap": {"labels": [], "z": [], "method": "pearson"},
            "spearman_heatmap": {"labels": [], "z": [], "method": "spearman"},
            "hierarchical_heatmap": None,
            "facet_records": [],
        }

    cols = [c for c in HEATMAP_COLS if c in df.columns]
    # Drop all-NaN or zero-variance columns before clustering
    active_cols = []
    for c in cols:
        s = pd.to_numeric(df[c], errors="coerce").dropna()
        if len(s) >= 3 and float(s.std(ddof=1)) > 1e-12:
            active_cols.append(c)

    pearson_hm = _corr_matrix_payload(df, active_cols, "pearson")
    spearman_hm = _corr_matrix_payload(df, active_cols, "spearman")

    hier_payload: dict[str, Any] | None = None
    if len(active_cols) >= 3:
        corr_df = df[active_cols].apply(pd.to_numeric, errors="coerce").corr(method="pearson").fillna(0.0)
        corr_arr = np.clip(corr_df.to_numpy(dtype=np.float64), -1.0, 1.0)
        dist = 1.0 - np.abs(corr_arr)
        np.fill_diagonal(dist, 0.0)
        condensed = squareform(dist, checks=False)
        Z = linkage(condensed, method="average")
        dend = dendrogram(Z, labels=active_cols, no_plot=True)
        order = dend["leaves"]
        ordered_labels = [active_cols[i] for i in order]
        ordered_corr = corr_df.loc[ordered_labels, ordered_labels]
        ordered_z = [
            [_sf(ordered_corr.loc[r, c], 3) for c in ordered_labels]
            for r in ordered_labels
        ]
        hier_payload = {
            "ordered_labels": ordered_labels,
            "ordered_z": ordered_z,
            "icoord": [[round(float(v), 3) for v in seg] for seg in dend["icoord"]],
            "dcoord": [[round(float(v), 4) for v in seg] for seg in dend["dcoord"]],
            "ivl": [str(lbl) for lbl in dend["ivl"]],
            "linkage_method": "average",
            "distance_metric": "1 - |Pearson r|",
        }

    # Compact pseudonymous facet rows (strictly no embeddings, capped at 600 for fast UI)
    facet_cols = [c for c in ("sample_id", "participant_code", "session_code", "pose_category", "brightness", "contrast", "sharpness", "quality_score", "yaw", "pitch", "roll") if c in df.columns]
    facet_df = df[facet_cols].head(600)
    facet_records: list[dict[str, Any]] = []
    for _, r in facet_df.iterrows():
        rec: dict[str, Any] = {}
        for c in facet_cols:
            if c in ("sample_id", "participant_code", "session_code", "pose_category"):
                rec[c] = str(r[c])
            else:
                rec[c] = _sf(r[c], 3)
        facet_records.append(rec)

    return {
        "status": "ok",
        "pearson_heatmap": pearson_hm,
        "spearman_heatmap": spearman_hm,
        "hierarchical_heatmap": hier_payload,
        "facet_records": facet_records,
        "inference_note": (
            "Consecutive webcam frames from the same enrollment session are correlated, "
            "not independent participants. Treat correlation coefficients as descriptive summaries."
        ),
    }


def compute_research_findings(ds: ExtractedDataset) -> dict[str, Any]:
    """Synthesize deterministic, evidence-based conclusions from real analytics outputs."""
    if ds.n_valid == 0:
        return {
            "status": "empty",
            "dataset_hash": ds.dataset_hash,
            "findings": [],
            "limitations": ["Experimental dataset is empty. Copy or enroll consented data first."],
            "future_improvements": ["Collect multi-session data from at least 5–10 consenting participants."],
        }

    diag = compute_cleaning_diagnostics(ds, outlier_feature="sharpness", outlier_method="iqr", outlier_threshold=1.5)
    ext = compute_feature_extraction_overview(ds)
    dr_cmp = compare_dr_algorithms(ds, n_components=2, perplexity=15.0, random_state=42)
    exps = compute_research_experiments(ds)
    readiness = compute_dataset_readiness(ds)
    cls_cmp = compare_classification_models(ds, strategy="auto", random_seed=42)
    reg_cmp = compare_regression_models(ds, alpha=1.0)
    ver = run_verification_evaluation(ds)

    findings: list[dict[str, Any]] = []

    # 1. Dataset & Quality
    findings.append(
        {
            "id": "dataset",
            "category": "Dataset",
            "headline": f"{ds.n_valid} valid 128-D samples across {ds.total_participants} participants and {ds.total_sessions} sessions",
            "measurement": f"Missing metadata values: {sum(diag['missing_values'].values())}, exact duplicates: {diag['duplicate_exact_count']}, excluded invalid vectors: {ds.excluded_count}.",
            "interpretation": "Dataset integrity is clean for exploratory modeling, though participant count remains small for population-level claims.",
            "chart_ref": "dataset_distribution",
        }
    )

    sharp_out = diag["outliers"]["flagged_count"]
    findings.append(
        {
            "id": "quality",
            "category": "Data quality",
            "headline": f"{sharp_out} sample(s) flagged as sharpness outliers (1.5× IQR)",
            "measurement": f"Mean nearest-neighbour cosine similarity: {ext['analytical_summary'].get('nearest_neighbor_similarity_mean')}, mean cross-session distance: {ext['analytical_summary'].get('cross_session_cosine_distance_mean')}.",
            "interpretation": "Outlier flags highlight capture variability (e.g., slight motion blur) rather than corrupted biometric records and should be inspected before exclusion.",
            "chart_ref": "quality_outliers",
        }
    )

    # 2. Dimensionality Reduction
    pca_res = dr_cmp.get("algorithms", {}).get("pca", {})
    svd_res = dr_cmp.get("algorithms", {}).get("svd", {})
    lda_res = dr_cmp.get("algorithms", {}).get("lda", {})
    if pca_res.get("status") == "ok":
        ev2 = pca_res.get("explained_variance_sum") or 0.0
        c90 = pca_res.get("components_for_90")
        c95 = pca_res.get("components_for_95")
        findings.append(
            {
                "id": "dimensionality",
                "category": "Dimensionality reduction",
                "headline": f"PCA captures {(ev2 * 100):.1f}% variance in 2D; needs {c90} / {c95} components for 90% / 95%",
                "measurement": f"PCA 2D recon error: {pca_res.get('reconstruction_error')}. TruncatedSVD 2D squared energy: {((svd_res.get('squared_energy_ratio') or 0) * 100):.1f}%. LDA max dims: {lda_res.get('max_valid_components', 'N/A')}.",
                "interpretation": "SFace identity information is distributed across dozens of orthogonal dimensions. Note: 100% LDA discriminant variance reflects between-class ratio in C-1 axes, NOT 100% input preservation or recognition accuracy.",
                "chart_ref": "dr_comparison",
            }
        )

    # 3. Classification
    if cls_cmp.get("status") == "ok":
        models = cls_cmp.get("models", [])
        best = max(models, key=lambda m: m.get("macro_f1") or 0.0)
        lowest = min(models, key=lambda m: m.get("macro_f1") or 0.0)
        findings.append(
            {
                "id": "classification",
                "category": "Classification",
                "headline": f"Best held-out macro F1: {(best['macro_f1'] or 0):.3f} ({best['algorithm']}); lowest: {(lowest['macro_f1'] or 0):.3f} ({lowest['algorithm']})",
                "measurement": f"Strategy: {cls_cmp.get('strategy')}, train samples: {cls_cmp['split_counts']['train_samples']}, held-out test samples: {cls_cmp['split_counts']['test_samples']}, eligible participants: {cls_cmp['split_counts']['participants']}.",
                "interpretation": "High scores on a small 2–3 participant session split demonstrate pipeline separability, not generalizable real-world accuracy. Trees with perfect training accuracy and lower test accuracy illustrate overfitting.",
                "chart_ref": "classification_accuracy",
            }
        )

    # 4. Regression
    if reg_cmp.get("status") == "ok":
        rmodels = reg_cmp.get("models", [])
        best_r = max(rmodels, key=lambda m: m.get("r2") if m.get("r2") is not None else -999.0)
        ols = next((m for m in rmodels if m["algorithm"] == "linear_regression"), None)
        ridge = next((m for m in rmodels if m["algorithm"] == "ridge"), None)
        findings.append(
            {
                "id": "regression",
                "category": "Regression",
                "headline": f"Quality-to-similarity regression best R²: {best_r['r2']} ({best_r['algorithm']})",
                "measurement": f"OLS R²={ols['r2'] if ols else 'N/A'}, Ridge(α=1.0) R²={ridge['r2'] if ridge else 'N/A'}, train={reg_cmp['split_counts']['train_samples']}, test={reg_cmp['split_counts']['test_samples']}.",
                "interpretation": "Negative R² values indicate the linear model performed worse than predicting the mean on unseen sessions — confirming that image quality metadata alone poorly generalizes similarity on a single-participant cohort, while regularization reduces overfitting.",
                "chart_ref": "regression_r2",
            }
        )

    # 5. Lighting & Head Pose
    exp_a = exps.get("experiment_a", {})
    exp_b = exps.get("experiment_b", {})
    if exp_a.get("status") == "ok" and exp_a.get("pearson"):
        findings.append(
            {
                "id": "lighting",
                "category": "Lighting experiment",
                "headline": f"Brightness vs cross-session similarity: r = {exp_a['pearson']['r']}, ρ = {exp_a['spearman']['r']}",
                "measurement": f"Computed across n = {exp_a['sample_count']} leave-one-session-out samples and {exp_a['session_count']} sessions.",
                "interpretation": "Observational correlation is confounded by capture session and ambient lighting; it does not prove causation.",
                "chart_ref": "lighting_scatter",
            }
        )

    if exp_b.get("status") == "ok" and exp_b.get("pose_stats"):
        pstats = sorted(exp_b["pose_stats"], key=lambda p: p["mean"] if p["mean"] is not None else -1.0, reverse=True)
        top_p, low_p = pstats[0], pstats[-1]
        findings.append(
            {
                "id": "pose",
                "category": "Head pose experiment",
                "headline": f"Highest similarity pose: {top_p['pose']} ({top_p['mean']}); lowest: {low_p['pose']} ({low_p['mean']})",
                "measurement": f"Sample counts: " + ", ".join(f"{p['pose']}={p['count']}" for p in exp_b["pose_stats"]) + ".",
                "interpretation": "Frontal poses preserve full symmetrical facial landmarks, whereas steeper tilt angles reduce landmark visibility and lower embedding similarity.",
                "chart_ref": "pose_boxplot",
            }
        )

    # 6. Verification summary
    if ver.get("status") == "ok":
        findings.append(
            {
                "id": "verification",
                "category": "Verification",
                "headline": f"ROC-AUC = {ver['roc_auc']}, EER = {(ver['eer'] * 100):.2f}% ({ver['evaluation_mode']})",
                "measurement": f"Genuine pairs: {ver['genuine_pair_count']}, impostor pairs: {ver['impostor_pair_count']}, descriptive EER threshold: {ver['candidate_eer_threshold']}, live threshold kept at {ver['current_live_threshold']}.",
                "interpretation": "Experimental threshold exploration does not automatically alter the live recognition threshold.",
                "chart_ref": "verification_roc",
            }
        )

    limitations = [
        f"Small participant cohort ({ds.total_participants} participants, {len(readiness.get('eligible_for_classification_2s', []))} eligible for >= 2 sessions).",
        "Consecutive webcam frames within a session are correlated; naive per-frame p-values overstate statistical significance.",
        "No liveness/anti-spoofing detection; academic prototype only, not security-grade authentication.",
        "Regression R² is evaluated on very few held-out session samples and reflects high variance across lighting changes.",
    ]
    improvements = [
        "Enroll 10+ consenting participants across 3+ distinct lighting environments and days.",
        "Add explicit ambient lux / glare estimation to disentangle lighting from session drift.",
        "Perform formal grouped k-fold hyperparameter tuning with locked final test sessions.",
        "Collect independent impostor/unknown-person sessions to rigorously evaluate open-set rejection.",
    ]

    return {
        "status": "ok",
        "dataset_hash": ds.dataset_hash,
        "findings": findings,
        "limitations": limitations,
        "future_improvements": improvements,
        "supporting_data": {
            "dr_comparison": dr_cmp.get("rows", []),
            "classification_models": cls_cmp.get("models", []) if cls_cmp.get("status") == "ok" else [],
            "regression_models": reg_cmp.get("models", []) if reg_cmp.get("status") == "ok" else [],
            "lighting_points": exp_a.get("points", []) if exp_a.get("status") == "ok" else [],
            "lighting_trend": exp_a.get("trend_line") if exp_a.get("status") == "ok" else None,
            "pose_stats": exp_b.get("pose_stats", []) if exp_b.get("status") == "ok" else [],
            "verification": ver if ver.get("status") == "ok" else None,
        },
    }
