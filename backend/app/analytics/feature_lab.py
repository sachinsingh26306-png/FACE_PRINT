"""Phase 6.3 Feature Engineering & Dimensionality Reduction Laboratory engine.

Strictly read-only on original biometric records. Raw 128-D embeddings are NEVER exposed.
All full-dataset supervised projections (LDA) and feature selections (ANOVA F) are clearly
labeled exploratory only — for Phase 6.4 evaluation they must be fitted strictly on training splits.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.feature_selection import VarianceThreshold, f_classif
from sklearn.manifold import TSNE

from app.analytics.dataset import ExtractedDataset, QUALITY_NUMERIC_COLS

SAFE_SELECTION_FEATURES: tuple[str, ...] = tuple(
    c for c in QUALITY_NUMERIC_COLS if c not in ("l2_norm",)
)
FORBIDDEN_ID_FEATURES: frozenset[str] = frozenset(
    {"sample_id", "participant_code", "session_code", "captured_at", "is_valid"}
)


def _sf(val: Any, digits: int = 4) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
        return round(f, digits) if math.isfinite(f) else None
    except Exception:
        return None


def _build_point_records(df: pd.DataFrame, coords: np.ndarray) -> list[dict[str, Any]]:
    dims = coords.shape[1]
    points: list[dict[str, Any]] = []
    for i in range(len(df)):
        row = df.iloc[i]
        pt: dict[str, Any] = {
            "sample_id": str(row["sample_id"]),
            "participant_code": str(row["participant_code"]),
            "session_code": str(row["session_code"]),
            "pose_category": str(row["pose_category"]),
            "x": _sf(coords[i, 0], 5),
            "y": _sf(coords[i, 1], 5) if dims >= 2 else None,
            "z": _sf(coords[i, 2], 5) if dims >= 3 else None,
        }
        points.append(pt)
    return points


def compute_feature_extraction_overview(ds: ExtractedDataset) -> dict[str, Any]:
    """Explain the extraction pipeline and compute analytical features without leakage."""
    pipeline_stages = [
        {"stage": "Image", "detail": "Raw BGR frame decoded strictly in memory (no disk storage)."},
        {"stage": "Detection", "detail": "YuNet ONNX detects face bounding boxes and 5 facial keypoints."},
        {"stage": "Facial alignment", "detail": "SFace alignCrop normalizes eye/nose/mouth geometry to canonical frame."},
        {"stage": "SFace embedding", "detail": "SFace ONNX maps aligned face crop to a 128-D feature vector."},
        {"stage": "L2 normalization", "detail": "Vector scaled to unit Euclidean norm so dot product equals cosine similarity."},
    ]

    df = ds.metadata_df
    mat = ds.valid_matrix
    if df.empty or mat.shape[0] == 0:
        return {
            "status": "empty",
            "pipeline_stages": pipeline_stages,
            "embedding_dim": int(mat.shape[1]) if mat.ndim == 2 else 128,
            "sample_count": 0,
            "analytical_summary": {},
        }

    # Head orientation magnitude
    yaw = pd.to_numeric(df["yaw"], errors="coerce")
    pitch = pd.to_numeric(df["pitch"], errors="coerce")
    orient_mag = np.sqrt(yaw.fillna(0.0) ** 2 + pitch.fillna(0.0) ** 2)
    valid_orient = orient_mag[yaw.notna() & pitch.notna()]

    # Nearest-neighbour cosine similarity (excluding self) in original 128-D space
    nn_sims: list[float] = []
    if mat.shape[0] >= 2:
        sim_mat = mat @ mat.T
        np.fill_diagonal(sim_mat, -np.inf)
        nn_sims = [float(v) for v in np.max(sim_mat, axis=1) if math.isfinite(float(v))]

    # Leave-one-session-out distance from reference centroid (no self-comparison leakage)
    cross_session_dists: list[float] = []
    session_spreads: list[dict[str, Any]] = []
    eligible, _ = ds.partition_by_session_eligibility(min_sessions=2)
    for p_code in eligible:
        p_idx = df.index[df["participant_code"] == p_code].tolist()
        sessions = sorted(df.loc[p_idx, "session_code"].unique().tolist())
        sess_centroids: list[np.ndarray] = []
        for s_code in sessions:
            q_idx = [i for i in p_idx if df.loc[i, "session_code"] == s_code]
            r_idx = [i for i in p_idx if df.loc[i, "session_code"] != s_code]
            if not q_idx or not r_idx:
                continue
            ref = mat[r_idx].mean(axis=0)
            rn = float(np.linalg.norm(ref))
            if rn > 1e-8:
                ref = ref / rn
                dists = 1.0 - (mat[q_idx] @ ref)
                cross_session_dists.extend(float(d) for d in dists)
            sc = mat[q_idx].mean(axis=0)
            sn = float(np.linalg.norm(sc))
            if sn > 1e-8:
                sess_centroids.append(sc / sn)
        if len(sess_centroids) >= 2:
            c_mat = np.stack(sess_centroids, axis=0)
            csim = c_mat @ c_mat.T
            iu = np.triu_indices(len(sess_centroids), k=1)
            session_spreads.append(
                {
                    "participant_code": p_code,
                    "session_count": len(sess_centroids),
                    "mean_between_session_cosine": _sf(np.mean(csim[iu]), 4),
                    "mean_between_session_distance": _sf(1.0 - np.mean(csim[iu]), 4),
                }
            )

    quality_vals = pd.to_numeric(df["quality_score"], errors="coerce").dropna()
    pose_consistency: list[dict[str, Any]] = []
    for pose, p_df in df.groupby("pose_category"):
        q_idx = p_df.index.tolist()
        if len(q_idx) >= 2:
            sub = mat[q_idx]
            cen = sub.mean(axis=0)
            cn = float(np.linalg.norm(cen))
            if cn > 1e-8:
                sims = sub @ (cen / cn)
                pose_consistency.append(
                    {
                        "pose_category": str(pose),
                        "sample_count": int(len(q_idx)),
                        "mean_similarity_to_pose_mean": _sf(np.mean(sims), 4),
                        "std_similarity": _sf(np.std(sims, ddof=1), 4),
                    }
                )

    return {
        "status": "ok",
        "pipeline_stages": pipeline_stages,
        "embedding_dim": int(mat.shape[1]),
        "sample_count": int(mat.shape[0]),
        "analytical_summary": {
            "head_orientation_magnitude_mean": _sf(valid_orient.mean(), 3) if not valid_orient.empty else None,
            "head_orientation_magnitude_max": _sf(valid_orient.max(), 3) if not valid_orient.empty else None,
            "nearest_neighbor_similarity_mean": _sf(np.mean(nn_sims), 4) if nn_sims else None,
            "nearest_neighbor_similarity_min": _sf(np.min(nn_sims), 4) if nn_sims else None,
            "cross_session_cosine_distance_mean": _sf(np.mean(cross_session_dists), 4) if cross_session_dists else None,
            "sample_quality_std": _sf(quality_vals.std(ddof=1), 4) if len(quality_vals) >= 2 else None,
            "sample_quality_iqr": _sf(np.percentile(quality_vals, 75) - np.percentile(quality_vals, 25), 4) if len(quality_vals) >= 2 else None,
            "session_to_session_variation": session_spreads,
            "pose_consistency": pose_consistency,
        },
        "leakage_notice": (
            "Analytical features are kept separate from identity-classification inputs. "
            "Cross-session distances exclude the query session to prevent self-comparison leakage."
        ),
    }


def compute_feature_selection(
    ds: ExtractedDataset,
    *,
    method: str = "variance_threshold",
    manual_features: list[str] | None = None,
    variance_threshold: float = 0.01,
    correlation_threshold: float = 0.85,
    top_k: int = 6,
) -> dict[str, Any]:
    """Run interactive feature selection on numeric metadata (never IDs/timestamps)."""
    df = ds.metadata_df
    available = [c for c in SAFE_SELECTION_FEATURES if c in df.columns] if not df.empty else list(SAFE_SELECTION_FEATURES)
    if df.empty or not available:
        return {
            "status": "empty",
            "method": method,
            "supervised": method == "anova_f",
            "original_count": 0,
            "selected_count": 0,
            "selected_features": [],
            "excluded_features": [],
            "scores": [],
        }

    # Block protected identifiers explicitly
    rejected_ids = [f for f in (manual_features or []) if f in FORBIDDEN_ID_FEATURES]
    work = df[available].apply(pd.to_numeric, errors="coerce")
    work = work.fillna(work.median(numeric_only=True))

    selected: list[str] = []
    excluded: list[str] = []
    scores: list[dict[str, Any]] = []
    criteria = ""
    supervised = False

    if method == "manual":
        chosen = [f for f in (manual_features or available[:6]) if f in available]
        selected = chosen
        excluded = [f for f in available if f not in selected]
        criteria = "User-selected metadata feature subset (identifiers blocked)."
        scores = [{"feature": f, "selected": f in selected, "score": None} for f in available]

    elif method == "variance_threshold":
        selector = VarianceThreshold(threshold=max(0.0, float(variance_threshold)))
        selector.fit(work.to_numpy(dtype=np.float64))
        variances = selector.variances_
        mask = selector.get_support()
        for f, var_v, keep in zip(available, variances, mask):
            if keep:
                selected.append(f)
            else:
                excluded.append(f)
            scores.append({"feature": f, "selected": bool(keep), "score": _sf(var_v, 5)})
        scores.sort(key=lambda x: x["score"] if x["score"] is not None else -1.0, reverse=True)
        criteria = f"Unsupervised variance >= {variance_threshold}."

    elif method == "correlation_redundancy":
        corr = work.corr(method="pearson").abs().fillna(0.0)
        dropped: set[str] = set()
        for i, col_i in enumerate(available):
            if col_i in dropped:
                continue
            for j in range(i + 1, len(available)):
                col_j = available[j]
                if col_j in dropped:
                    continue
                if float(corr.loc[col_i, col_j]) > correlation_threshold:
                    dropped.add(col_j)
        selected = [f for f in available if f not in dropped]
        excluded = [f for f in available if f in dropped]
        for f in available:
            others = corr[f].drop(labels=[f], errors="ignore")
            max_c = float(others.max()) if not others.empty else 0.0
            scores.append({"feature": f, "selected": f in selected, "score": _sf(max_c, 4)})
        scores.sort(key=lambda x: x["score"] if x["score"] is not None else -1.0, reverse=True)
        criteria = f"Unsupervised redundancy filter: drops second feature when |r| > {correlation_threshold}."

    elif method == "anova_f":
        supervised = True
        y = df["participant_code"].astype(str).to_numpy()
        if len(np.unique(y)) < 2:
            return {
                "status": "insufficient_data",
                "method": method,
                "supervised": True,
                "reason": "ANOVA F-score requires at least 2 distinct participant classes.",
                "original_count": len(available),
                "selected_count": 0,
                "selected_features": [],
                "excluded_features": available,
                "scores": [],
            }
        f_vals, p_vals = f_classif(work.to_numpy(dtype=np.float64), y)
        pairs = []
        for f, fv, pv in zip(available, f_vals, p_vals):
            pairs.append((f, _sf(fv, 4), _sf(pv, 6)))
        pairs.sort(key=lambda t: t[1] if t[1] is not None else -1.0, reverse=True)
        k_eff = max(1, min(len(pairs), int(top_k)))
        selected = [p[0] for p in pairs[:k_eff]]
        excluded = [p[0] for p in pairs[k_eff:]]
        scores = [{"feature": f, "selected": f in selected, "score": fv, "p_value": pv} for f, fv, pv in pairs]
        criteria = f"Supervised ANOVA F-score top-{k_eff} features (exploratory only — fit on train split during evaluation)."
    else:
        raise ValueError(f"Unsupported feature selection method: {method}")

    return {
        "status": "ok",
        "method": method,
        "supervised": supervised,
        "original_count": len(available),
        "selected_count": len(selected),
        "selected_features": selected,
        "excluded_features": excluded,
        "rejected_identifier_inputs": rejected_ids,
        "criteria": criteria,
        "scores": scores,
        "leakage_notice": (
            "Supervised feature selection (ANOVA F-score) is exploratory on the full dataset; "
            "during Phase 6.4 model evaluation it must be fitted strictly on training data."
        ),
    }


def compute_interaction_features(ds: ExtractedDataset) -> dict[str, Any]:
    """Compute interpretable derived metadata features with formulas and distributions."""
    df = ds.metadata_df
    if df.empty:
        return {"status": "empty", "features": [], "preview_rows": []}

    yaw = pd.to_numeric(df["yaw"], errors="coerce")
    pitch = pd.to_numeric(df["pitch"], errors="coerce")
    roll = pd.to_numeric(df["roll"], errors="coerce")
    brightness = pd.to_numeric(df["brightness"], errors="coerce")
    contrast = pd.to_numeric(df["contrast"], errors="coerce")

    derived_map = {
        "head_orientation_magnitude": {
            "label": "Head orientation magnitude",
            "formula": "sqrt(yaw² + pitch²)",
            "explanation": "Measures total angular distance from a neutral frontal pose (degrees).",
            "series": np.sqrt(yaw**2 + pitch**2),
        },
        "brightness_x_contrast": {
            "label": "Brightness × Contrast",
            "formula": "brightness * contrast",
            "explanation": "Interaction capturing combined luminance level and tonal spread.",
            "series": brightness * contrast,
        },
        "combined_pose_deviation": {
            "label": "Combined pose deviation",
            "formula": "|yaw| + |pitch| + |roll|",
            "explanation": "L1 sum of absolute Euler head rotation deviations (degrees).",
            "series": yaw.abs() + pitch.abs() + roll.abs(),
        },
    }

    features_out: list[dict[str, Any]] = []
    preview_df = df[["sample_id", "participant_code", "pose_category"]].copy()
    for key, info in derived_map.items():
        s = info["series"].replace([np.inf, -np.inf], np.nan)
        valid = s.dropna()
        preview_df[key] = s
        features_out.append(
            {
                "key": key,
                "label": info["label"],
                "formula": info["formula"],
                "explanation": info["explanation"],
                "count": int(len(valid)),
                "missing": int(s.isna().sum()),
                "mean": _sf(valid.mean(), 3) if not valid.empty else None,
                "std": _sf(valid.std(ddof=1), 3) if len(valid) >= 2 else None,
                "min": _sf(valid.min(), 3) if not valid.empty else None,
                "median": _sf(valid.median(), 3) if not valid.empty else None,
                "max": _sf(valid.max(), 3) if not valid.empty else None,
                "histogram_values": [_sf(v, 3) for v in valid.tolist()],
            }
        )

    preview_rows = []
    for _, r in preview_df.head(10).iterrows():
        preview_rows.append(
            {
                "sample_id": str(r["sample_id"]),
                "participant_code": str(r["participant_code"]),
                "pose_category": str(r["pose_category"]),
                "head_orientation_magnitude": _sf(r["head_orientation_magnitude"], 2),
                "brightness_x_contrast": _sf(r["brightness_x_contrast"], 1),
                "combined_pose_deviation": _sf(r["combined_pose_deviation"], 2),
            }
        )

    return {
        "status": "ok",
        "features": features_out,
        "preview_rows": preview_rows,
        "notice": (
            "Derived metadata interactions are kept separate from 128-D identity-classification "
            "features by default and are not validated biometric quality standards."
        ),
    }


def _run_pca_internal(df: pd.DataFrame, mat: np.ndarray, n_components: int) -> dict[str, Any]:
    t0 = time.perf_counter()
    n_samples, n_features = mat.shape
    max_k = min(n_samples, n_features)
    if n_samples < 2 or max_k < 1:
        return {"status": "insufficient_data", "algorithm": "pca", "reason": "At least 2 valid samples required for PCA."}

    k = max(1, min(max_k, int(n_components)))
    full_pca = PCA(n_components=max_k)
    full_pca.fit(mat)
    full_cum = np.cumsum(full_pca.explained_variance_ratio_)
    c90 = int(np.searchsorted(full_cum, 0.90) + 1)
    c95 = int(np.searchsorted(full_cum, 0.95) + 1)

    pca = PCA(n_components=k)
    coords = pca.fit_transform(mat)
    recon = pca.inverse_transform(coords)
    frob_err = float(np.linalg.norm(mat - recon, ord="fro"))
    total_norm = float(np.linalg.norm(mat - mat.mean(axis=0), ord="fro"))
    rel_err = frob_err / max(total_norm, 1e-12)

    evr = [float(v) for v in pca.explained_variance_ratio_]
    cum_evr = [float(v) for v in np.cumsum(evr)]
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)

    return {
        "status": "ok",
        "algorithm": "pca",
        "supervised": False,
        "purpose": "Linear variance-preserving dimensionality reduction & exploratory projection.",
        "input_dims": int(n_features),
        "output_dims": int(k),
        "max_valid_components": int(max_k),
        "explained_variance_ratios": [_sf(v, 5) for v in evr],
        "cumulative_explained_variance": [_sf(v, 5) for v in cum_evr],
        "explained_variance_sum": _sf(sum(evr), 5),
        "components_for_90": c90 if c90 <= max_k else None,
        "components_for_95": c95 if c95 <= max_k else None,
        "reconstruction_error": _sf(frob_err, 5),
        "relative_reconstruction_error": _sf(rel_err, 5),
        "runtime_ms": elapsed_ms,
        "points": _build_point_records(df, coords[:, : min(3, k)]),
        "formula": "X_centered = U Σ Vᵀ; Z = X_centered V_k (orthogonal directions of maximum variance).",
    }


def _run_lda_internal(df: pd.DataFrame, mat: np.ndarray, n_components: int) -> dict[str, Any]:
    t0 = time.perf_counter()
    n_samples, n_features = mat.shape
    labels = df["participant_code"].astype(str).to_numpy()
    n_classes = int(len(np.unique(labels)))
    max_k = min(n_features, max(0, n_classes - 1))
    if n_samples < 3 or n_classes < 2 or max_k < 1:
        return {
            "status": "insufficient_data",
            "algorithm": "lda",
            "supervised": True,
            "num_classes": n_classes,
            "max_valid_components": max_k,
            "reason": "LDA requires at least 2 distinct classes (max components = min(features, classes - 1)).",
        }

    k = max(1, min(max_k, int(n_components)))
    lda = LinearDiscriminantAnalysis(n_components=k, solver="svd")
    coords = lda.fit_transform(mat, labels)
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
    evr = getattr(lda, "explained_variance_ratio_", None)

    return {
        "status": "ok",
        "algorithm": "lda",
        "supervised": True,
        "purpose": "Exploratory supervised linear projection maximizing between-class / within-class variance.",
        "input_dims": int(n_features),
        "output_dims": int(k),
        "num_classes": n_classes,
        "max_valid_components": int(max_k),
        "explained_variance_ratios": [_sf(v, 5) for v in evr] if evr is not None else None,
        "explained_variance_sum": _sf(float(np.sum(evr)), 5) if evr is not None else None,
        "reconstruction_error": None,
        "runtime_ms": elapsed_ms,
        "points": _build_point_records(df, coords[:, : min(3, k)]),
        "formula": "Maximize J(W) = det(Wᵀ S_B W) / det(Wᵀ S_W W); max components = min(d, C - 1).",
        "notice": "Exploratory full-dataset supervised visualization. Fit LDA strictly on training data during Phase 6.4.",
    }


def _run_svd_internal(df: pd.DataFrame, mat: np.ndarray, n_components: int) -> dict[str, Any]:
    t0 = time.perf_counter()
    n_samples, n_features = mat.shape
    max_k = min(n_samples, n_features) - 1 if min(n_samples, n_features) > 1 else 0
    if n_samples < 2 or max_k < 1:
        return {"status": "insufficient_data", "algorithm": "svd", "reason": "At least 2 valid samples required for TruncatedSVD."}

    k = max(1, min(max_k, int(n_components)))
    svd = TruncatedSVD(n_components=k, random_state=42)
    coords = svd.fit_transform(mat)
    recon = svd.inverse_transform(coords)
    frob_err = float(np.linalg.norm(mat - recon, ord="fro"))

    full_singular = np.linalg.svd(mat, compute_uv=False)
    total_energy = float(np.sum(full_singular**2))
    retained_energy = float(np.sum(svd.singular_values_**2))
    energy_ratio = retained_energy / max(total_energy, 1e-12)
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)

    return {
        "status": "ok",
        "algorithm": "svd",
        "supervised": False,
        "purpose": "Uncentered matrix factorization (TruncatedSVD); energy differs from centered PCA variance.",
        "input_dims": int(n_features),
        "output_dims": int(k),
        "max_valid_components": int(max_k),
        "original_shape": [int(n_samples), int(n_features)],
        "reduced_shape": [int(coords.shape[0]), int(coords.shape[1])],
        "singular_values": [_sf(v, 5) for v in svd.singular_values_],
        "full_spectrum": [_sf(v, 5) for v in full_singular[: min(40, len(full_singular))]],
        "squared_energy_ratio": _sf(energy_ratio, 5),
        "reconstruction_error": _sf(frob_err, 5),
        "runtime_ms": elapsed_ms,
        "points": _build_point_records(df, coords[:, : min(3, k)]),
        "formula": "X ≈ U_k Σ_k V_kᵀ (uncentered; squared singular values measure signal energy, not centered variance).",
    }


def _run_tsne_internal(
    df: pd.DataFrame,
    mat: np.ndarray,
    *,
    n_components: int = 2,
    perplexity: float = 15.0,
    random_state: int = 42,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    n_samples, n_features = mat.shape
    if n_samples < 6:
        return {
            "status": "insufficient_data",
            "algorithm": "tsne",
            "supervised": False,
            "reason": "t-SNE requires at least 6 samples for a meaningful neighbourhood projection.",
        }

    dims = 3 if int(n_components) >= 3 else 2
    max_perp = max(2.0, float(n_samples - 1) - 0.1)
    safe_perp = max(2.0, min(max_perp, float(perplexity)))
    if safe_perp >= n_samples:
        return {
            "status": "invalid_config",
            "algorithm": "tsne",
            "reason": f"Perplexity ({perplexity}) must be strictly less than sample count ({n_samples}).",
        }

    tsne = TSNE(
        n_components=dims,
        perplexity=safe_perp,
        random_state=int(random_state),
        init="pca",
        learning_rate="auto",
    )
    coords = tsne.fit_transform(mat)
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)

    return {
        "status": "ok",
        "algorithm": "tsne",
        "supervised": False,
        "purpose": "Non-linear exploratory visualization preserving local neighbourhoods only.",
        "input_dims": int(n_features),
        "output_dims": int(dims),
        "perplexity_used": round(safe_perp, 2),
        "random_state": int(random_state),
        "explained_variance_sum": None,
        "reconstruction_error": None,
        "runtime_ms": elapsed_ms,
        "points": _build_point_records(df, coords),
        "formula": "Minimizes KL(P || Q) between high-D Gaussian and low-D Student-t neighbourhood distributions.",
        "notice": "t-SNE has NO explained variance and must NOT be used for live recognition or held-out classification.",
    }


def run_dimensionality_reduction(
    ds: ExtractedDataset,
    *,
    algorithm: str = "pca",
    n_components: int = 3,
    perplexity: float = 15.0,
    random_state: int = 42,
) -> dict[str, Any]:
    df = ds.metadata_df
    mat = ds.valid_matrix
    if df.empty or mat.shape[0] == 0:
        return {"status": "empty", "algorithm": algorithm, "reason": "Experimental dataset is empty."}

    algo = algorithm.lower()
    if algo == "pca":
        return _run_pca_internal(df, mat, n_components)
    if algo == "lda":
        return _run_lda_internal(df, mat, n_components)
    if algo == "svd":
        return _run_svd_internal(df, mat, n_components)
    if algo == "tsne":
        return _run_tsne_internal(df, mat, n_components=n_components, perplexity=perplexity, random_state=random_state)
    raise ValueError(f"Unsupported dimensionality reduction algorithm: {algorithm}")


def compare_dr_algorithms(
    ds: ExtractedDataset,
    *,
    n_components: int = 2,
    perplexity: float = 15.0,
    random_state: int = 42,
) -> dict[str, Any]:
    """Run PCA, LDA, SVD, and t-SNE side-by-side on the exact same dataset & sample order."""
    df = ds.metadata_df
    mat = ds.valid_matrix
    if df.empty or mat.shape[0] == 0:
        return {"status": "empty", "rows": [], "algorithms": {}}

    results = {
        "pca": _run_pca_internal(df, mat, n_components),
        "lda": _run_lda_internal(df, mat, min(n_components, max(1, df["participant_code"].nunique() - 1))),
        "svd": _run_svd_internal(df, mat, n_components),
        "tsne": _run_tsne_internal(df, mat, n_components=2, perplexity=perplexity, random_state=random_state),
    }

    summary_rows: list[dict[str, Any]] = []
    for name, res in results.items():
        summary_rows.append(
            {
                "algorithm": name.upper(),
                "status": res.get("status"),
                "supervised": res.get("supervised"),
                "input_dims": res.get("input_dims"),
                "output_dims": res.get("output_dims"),
                "runtime_ms": res.get("runtime_ms"),
                "explained_variance_or_energy": res.get("explained_variance_sum") if name != "svd" else res.get("squared_energy_ratio"),
                "metric_label": "Explained variance" if name in ("pca", "lda") else ("Squared singular energy" if name == "svd" else "N/A (non-linear)"),
                "reconstruction_error": res.get("reconstruction_error"),
                "purpose": res.get("purpose"),
                "reason": res.get("reason"),
            }
        )

    return {
        "status": "ok",
        "sample_count": int(len(df)),
        "input_dims": int(mat.shape[1]),
        "rows": summary_rows,
        "algorithms": results,
    }


def load_pipeline_config(data_dir: Path) -> dict[str, Any]:
    path = data_dir / "pipeline_config.json"
    default_cfg = {
        "dataset_version": None,
        "feature_selection_method": "variance_threshold",
        "preprocessing_method": "none",
        "dr_method": "pca",
        "n_components": 3,
        "random_seed": 42,
    }
    if not path.is_file():
        return default_cfg
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return {**default_cfg, **(data if isinstance(data, dict) else {})}
    except Exception:
        return default_cfg


def save_pipeline_config(data_dir: Path, cfg: dict[str, Any]) -> dict[str, Any]:
    data_dir.mkdir(parents=True, exist_ok=True)
    path = data_dir / "pipeline_config.json"
    clean = {
        "dataset_version": cfg.get("dataset_version"),
        "feature_selection_method": str(cfg.get("feature_selection_method", "variance_threshold")),
        "preprocessing_method": str(cfg.get("preprocessing_method", "none")),
        "dr_method": str(cfg.get("dr_method", "pca")),
        "n_components": int(cfg.get("n_components", 3)),
        "random_seed": int(cfg.get("random_seed", 42)),
    }
    path.write_text(json.dumps(clean, indent=2), encoding="utf-8")
    return clean
