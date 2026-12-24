"""Consolidated Face Universe dataset builder and 128-D nearest-neighbour queries.

Every sample entry is keyed and linked explicitly by its stable `sample_id` so PCA
coordinates, participant codes, cluster assignments, quality metrics, and pose
angles can never drift out of alignment. Raw 128-D embedding vectors are NEVER
returned through any API response.
"""

from __future__ import annotations

import math

import numpy as np
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
from sklearn.decomposition import PCA

from app.analytics.clustering import _safe_eval
from app.analytics.dataset import ExtractedDataset


def _clean_float(val, digits: int = 4) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f):
        return None
    return round(f, digits)


def _compute_cluster_maps(ds: ExtractedDataset) -> dict:
    """Compute K-Means, DBSCAN, and Agglomerative maps keyed strictly by `sample_id`."""
    X = ds.valid_matrix
    df = ds.metadata_df
    n_samples = X.shape[0]

    if n_samples < 4:
        return {
            "available": False,
            "reason": "At least 4 valid samples are required for clustering.",
            "kmeans": {"available": False, "k_values": [], "default_k": None, "metrics_by_k": {}, "assignments_by_k": {}},
            "dbscan": {"available": False, "eps_values": [], "default_eps": None, "min_samples": None, "metrics_by_eps": {}, "assignments_by_eps": {}},
            "agglomerative": {"available": False, "k_values": [], "default_k": None, "metrics_by_k": {}, "assignments_by_k": {}},
        }

    true_labels = df["participant_code"].to_numpy()
    sample_ids = [str(s) for s in df["sample_id"].tolist()]
    max_k = min(8, n_samples - 1)
    k_values = list(range(2, max_k + 1))

    # 1. K-Means across all valid K
    km_metrics: dict[str, dict] = {}
    km_assign: dict[str, dict[str, int]] = {}
    best_km_k = k_values[0]
    best_km_sil = -2.0
    for k in k_values:
        km = KMeans(n_clusters=k, n_init=10, random_state=42)
        labels = km.fit_predict(X)
        metrics = _safe_eval(X, labels, true_labels, metric="euclidean")
        key = str(k)
        km_metrics[key] = {"k": k, "inertia": round(float(km.inertia_), 4), **metrics}
        km_assign[key] = {sid: int(lbl) for sid, lbl in zip(sample_ids, labels)}
        sil = metrics["silhouette"] if metrics["silhouette"] is not None else -2.0
        if sil > best_km_sil:
            best_km_sil = sil
            best_km_k = k

    # 2. DBSCAN (cosine metric) across candidate eps values
    eps_values = [0.15, 0.20, 0.25, 0.35, 0.45, 0.55]
    min_samples = min(3, max(2, n_samples // 10))
    db_metrics: dict[str, dict] = {}
    db_assign: dict[str, dict[str, int]] = {}
    best_eps = eps_values[2]
    best_db_sil = -2.0
    for eps in eps_values:
        db = DBSCAN(eps=eps, min_samples=min_samples, metric="cosine")
        labels = db.fit_predict(X)
        metrics = _safe_eval(X, labels, true_labels, metric="cosine")
        key = f"{eps:.2f}"
        db_metrics[key] = {"eps": eps, "min_samples": min_samples, **metrics}
        db_assign[key] = {sid: int(lbl) for sid, lbl in zip(sample_ids, labels)}
        sil = metrics["silhouette"] if metrics["silhouette"] is not None else -2.0
        if sil > best_db_sil:
            best_db_sil = sil
            best_eps = eps

    # 3. Agglomerative Hierarchical (cosine, average linkage)
    agg_metrics: dict[str, dict] = {}
    agg_assign: dict[str, dict[str, int]] = {}
    best_agg_k = k_values[0]
    best_agg_sil = -2.0
    for k in k_values:
        agg = AgglomerativeClustering(n_clusters=k, metric="cosine", linkage="average")
        labels = agg.fit_predict(X)
        metrics = _safe_eval(X, labels, true_labels, metric="cosine")
        key = str(k)
        agg_metrics[key] = {"k": k, **metrics}
        agg_assign[key] = {sid: int(lbl) for sid, lbl in zip(sample_ids, labels)}
        sil = metrics["silhouette"] if metrics["silhouette"] is not None else -2.0
        if sil > best_agg_sil:
            best_agg_sil = sil
            best_agg_k = k

    return {
        "available": True,
        "kmeans": {
            "available": True,
            "k_values": k_values,
            "default_k": best_km_k,
            "metrics_by_k": km_metrics,
            "assignments_by_k": km_assign,
        },
        "dbscan": {
            "available": True,
            "eps_values": eps_values,
            "default_eps": f"{best_eps:.2f}",
            "min_samples": min_samples,
            "metrics_by_eps": db_metrics,
            "assignments_by_eps": db_assign,
        },
        "agglomerative": {
            "available": True,
            "k_values": k_values,
            "default_k": best_agg_k,
            "metrics_by_k": agg_metrics,
            "assignments_by_k": agg_assign,
        },
    }


def _compute_uniform_bounds(coords: np.ndarray, has_3d: bool) -> dict:
    """Compute bounding box & isotropic center/radius without stretching axes."""
    if coords.shape[0] == 0:
        return {"min": [0.0, 0.0, 0.0], "max": [0.0, 0.0, 0.0], "center": [0.0, 0.0, 0.0], "radius": 1.0}
    xs = coords[:, 0]
    ys = coords[:, 1]
    zs = coords[:, 2] if has_3d else np.zeros_like(xs)

    bmin = np.array([float(xs.min()), float(ys.min()), float(zs.min())], dtype=np.float64)
    bmax = np.array([float(xs.max()), float(ys.max()), float(zs.max())], dtype=np.float64)
    center = (bmin + bmax) * 0.5
    stacked = np.stack([xs, ys, zs], axis=1)
    dists = np.linalg.norm(stacked - center, axis=1)
    radius = float(np.max(dists)) if dists.size > 0 else 1.0
    if not math.isfinite(radius) or radius <= 1e-6:
        radius = 1.0

    return {
        "min": [round(float(v), 5) for v in bmin],
        "max": [round(float(v), 5) for v in bmax],
        "center": [round(float(v), 5) for v in center],
        "radius": round(radius, 5),
    }


def compute_universe_payload(ds: ExtractedDataset) -> dict:
    """Build consolidated, sample-ID-aligned payload for Face Universe."""
    X = ds.valid_matrix
    df = ds.metadata_df
    n_samples = X.shape[0]

    base_summary = {
        "dataset_hash": ds.dataset_hash,
        "total_participants": ds.total_participants,
        "participants_with_valid_samples": ds.n_participants_with_valid,
        "total_sessions": ds.total_sessions,
        "total_valid_samples": n_samples,
        "excluded_samples": ds.excluded_count,
    }

    if n_samples < 2:
        return {
            "status": "insufficient_data",
            "message": (
                "Add a face profile to explore how your facial samples group in space."
                if n_samples == 0
                else "At least 2 valid facial samples are required to compute a projection."
            ),
            "summary": base_summary,
            "pca": None,
            "bounds": None,
            "samples": [],
            "facets": {"participants": [], "sessions": [], "poses": [], "quality_range": None},
            "clusters": _compute_cluster_maps(ds),
        }

    n_features = X.shape[1]
    max_components = min(n_samples, n_features)
    pca = PCA(n_components=max_components, random_state=42)
    coords_full = pca.fit_transform(X)

    # Validate coordinates are strictly finite
    if not np.all(np.isfinite(coords_full)):
        return {
            "status": "error",
            "message": "Projection produced non-finite coordinates.",
            "summary": base_summary,
            "pca": None,
            "bounds": None,
            "samples": [],
            "facets": {"participants": [], "sessions": [], "poses": [], "quality_range": None},
            "clusters": _compute_cluster_maps(ds),
        }

    evr = pca.explained_variance_ratio_
    cum = np.cumsum(evr)
    has_2d = max_components >= 2
    has_3d = max_components >= 3
    comp_90 = int(np.searchsorted(cum, 0.90) + 1) if float(cum[-1]) >= 0.90 else max_components
    comp_95 = int(np.searchsorted(cum, 0.95) + 1) if float(cum[-1]) >= 0.95 else max_components

    # Compute normalized 128-D participant centroids for descriptive distance readout
    codes = df["participant_code"].to_numpy()
    p_centroids: dict[str, np.ndarray] = {}
    for code in sorted(set(codes.tolist())):
        mask = codes == code
        c = np.mean(X[mask], axis=0)
        cn = float(np.linalg.norm(c))
        p_centroids[code] = (c / cn if cn > 1e-8 else c).astype(np.float32)

    samples: list[dict] = []
    q_values: list[float] = []
    participant_counts: dict[str, int] = {}
    session_counts: dict[str, int] = {}
    session_participant: dict[str, str] = {}
    pose_counts: dict[str, int] = {}

    for i in range(n_samples):
        row = df.iloc[i]
        sid = str(row["sample_id"])
        p_code = str(row["participant_code"])
        s_code = str(row["session_code"])
        pose = str(row["pose_category"])
        q_score = _clean_float(row.get("quality_score"), 3)
        if q_score is not None:
            q_values.append(q_score)

        cent = p_centroids[p_code]
        cos_c = float(np.clip(np.dot(X[i], cent), -1.0, 1.0))
        l2_c = float(np.linalg.norm(X[i] - cent))

        participant_counts[p_code] = participant_counts.get(p_code, 0) + 1
        session_counts[s_code] = session_counts.get(s_code, 0) + 1
        session_participant[s_code] = p_code
        pose_counts[pose] = pose_counts.get(pose, 0) + 1

        samples.append(
            {
                "sample_id": sid,
                "participant_code": p_code,
                "session_code": s_code,
                "pose_category": pose,
                "x": round(float(coords_full[i, 0]), 5),
                "y": round(float(coords_full[i, 1]), 5) if has_2d else 0.0,
                "z": round(float(coords_full[i, 2]), 5) if has_3d else None,
                "quality_score": q_score,
                "detection_score": _clean_float(row.get("detection_score"), 3),
                "brightness": _clean_float(row.get("brightness"), 1),
                "contrast": _clean_float(row.get("contrast"), 1),
                "sharpness": _clean_float(row.get("sharpness"), 1),
                "face_ratio": _clean_float(row.get("face_ratio"), 3),
                "yaw": _clean_float(row.get("yaw"), 1),
                "pitch": _clean_float(row.get("pitch"), 1),
                "roll": _clean_float(row.get("roll"), 1),
                "cosine_to_centroid_128d": round(cos_c, 4),
                "l2_to_centroid_128d": round(l2_c, 4),
                "captured_at": str(row["captured_at"]) if row.get("captured_at") else None,
            }
        )

    # Validate strict sample_id uniqueness
    assert len({s["sample_id"] for s in samples}) == len(samples)

    bounds = _compute_uniform_bounds(coords_full, has_3d=has_3d)
    clusters = _compute_cluster_maps(ds)

    participants_facet = [
        {"code": code, "count": participant_counts[code]}
        for code in sorted(participant_counts.keys())
    ]
    sessions_facet = [
        {"code": code, "participant_code": session_participant[code], "count": session_counts[code]}
        for code in sorted(session_counts.keys())
    ]
    pose_order = ("front", "left", "right", "up", "down")
    ordered_poses = [p for p in pose_order if p in pose_counts] + sorted(
        p for p in pose_counts if p not in pose_order
    )
    poses_facet = [{"pose": p, "count": pose_counts[p]} for p in ordered_poses]

    quality_range = (
        {"min": round(min(q_values), 3), "max": round(max(q_values), 3)}
        if q_values
        else None
    )

    return {
        "status": "ok",
        "summary": base_summary,
        "pca": {
            "input_dim": n_features,
            "total_components": max_components,
            "has_2d": has_2d,
            "has_3d": has_3d,
            "variance_pc1": round(float(evr[0]), 4),
            "variance_pc2": round(float(evr[1]), 4) if has_2d else None,
            "variance_pc3": round(float(evr[2]), 4) if has_3d else None,
            "variance_2d": round(float(cum[1]), 4) if has_2d else round(float(cum[0]), 4),
            "variance_3d": round(float(cum[2]), 4) if has_3d else None,
            "components_for_90_pct": comp_90,
            "components_for_95_pct": comp_95,
        },
        "bounds": bounds,
        "samples": samples,
        "facets": {
            "participants": participants_facet,
            "sessions": sessions_facet,
            "poses": poses_facet,
            "quality_range": quality_range,
        },
        "clusters": clusters,
    }


def compute_sample_neighbors(ds: ExtractedDataset, sample_id: str, *, k: int = 5) -> dict | None:
    """Find nearest samples in the ORIGINAL 128-D embedding space.

    Also reports projected PCA Euclidean distance so users can clearly see how
    dimensionality reduction distorts distances. Never returns raw embeddings.
    """
    df = ds.metadata_df
    X = ds.valid_matrix
    if df.empty or X.shape[0] < 2:
        return None

    ids = [str(s) for s in df["sample_id"].tolist()]
    if sample_id not in ids:
        return None

    target_idx = ids.index(sample_id)
    target_vec = X[target_idx]
    target_participant = str(df.iloc[target_idx]["participant_code"])

    # Real 128-D cosine similarity & Euclidean distance
    cos_sims = np.clip(X @ target_vec, -1.0, 1.0)
    l2_dists = np.linalg.norm(X - target_vec, axis=1)

    # Projected PCA distance (computed consistently on same valid_matrix)
    n_comp = min(3, X.shape[0], X.shape[1])
    pca = PCA(n_components=n_comp, random_state=42)
    coords = pca.fit_transform(X)
    proj_dists = np.linalg.norm(coords - coords[target_idx], axis=1)

    candidates = [i for i in range(len(ids)) if i != target_idx]
    # Rank strictly by ORIGINAL 128-D cosine similarity (highest first)
    candidates.sort(key=lambda i: float(cos_sims[i]), reverse=True)
    effective_k = max(1, min(k, len(candidates)))

    neighbors: list[dict] = []
    for i in candidates[:effective_k]:
        row = df.iloc[i]
        p_code = str(row["participant_code"])
        neighbors.append(
            {
                "sample_id": ids[i],
                "participant_code": p_code,
                "same_participant": p_code == target_participant,
                "session_code": str(row["session_code"]),
                "pose_category": str(row["pose_category"]),
                "cosine_similarity_128d": round(float(cos_sims[i]), 4),
                "euclidean_distance_128d": round(float(l2_dists[i]), 4),
                "projected_distance": round(float(proj_dists[i]), 4),
                "projected_dims": n_comp,
            }
        )

    return {
        "sample_id": sample_id,
        "participant_code": target_participant,
        "k": effective_k,
        "ranking_space": "128d_cosine_similarity",
        "neighbors": neighbors,
        "note": (
            "Neighbors are ranked by cosine similarity in the original 128-dimensional "
            "embedding space. Projected 2D/3D distances can differ because PCA discards variance."
        ),
    }
