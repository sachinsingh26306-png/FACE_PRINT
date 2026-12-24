"""PCA (and optional t-SNE) dimensionality reduction for exploration and Phase 4 Face Universe."""

from __future__ import annotations

import numpy as np
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

from app.analytics.dataset import ExtractedDataset


def compute_pca_projection(ds: ExtractedDataset, *, include_tsne: bool = False) -> dict:
    """Project 128-D normalized embeddings into 2D/3D PCA coordinates.

    Never fabricates a 3rd dimension when fewer than 3 meaningful components exist.
    """
    X = ds.valid_matrix
    df = ds.metadata_df
    n_samples, n_features = X.shape

    if n_samples < 3:
        return {
            "status": "insufficient_data",
            "message": "At least 3 valid samples are required for PCA projection.",
            "n_samples": n_samples,
            "explained_variance_ratio": [],
            "cumulative_variance": [],
            "components_for_90_pct": None,
            "components_for_95_pct": None,
            "has_3d": False,
            "points": [],
        }

    max_components = min(n_samples, n_features)
    pca_full = PCA(n_components=max_components, random_state=42)
    coords = pca_full.fit_transform(X)

    evr = pca_full.explained_variance_ratio_
    cum = np.cumsum(evr)

    comp_90 = int(np.searchsorted(cum, 0.90) + 1) if float(cum[-1]) >= 0.90 else max_components
    comp_95 = int(np.searchsorted(cum, 0.95) + 1) if float(cum[-1]) >= 0.95 else max_components
    has_3d = max_components >= 3

    points: list[dict] = []
    for i in range(n_samples):
        row = df.iloc[i]
        points.append(
            {
                "sample_id": str(row["sample_id"]),
                "participant_code": str(row["participant_code"]),
                "session_code": str(row["session_code"]),
                "pose_category": str(row["pose_category"]),
                "quality_score": round(float(row["quality_score"]), 3) if np.isfinite(row["quality_score"]) else None,
                "x": round(float(coords[i, 0]), 5),
                "y": round(float(coords[i, 1]), 5),
                "z": round(float(coords[i, 2]), 5) if has_3d else None,
            }
        )

    tsne_points: list[dict] | None = None
    if include_tsne and n_samples >= 15:
        perp = float(min(30, max(5, (n_samples - 1) // 3)))
        tsne = TSNE(n_components=2, perplexity=perp, random_state=42, init="pca", learning_rate="auto")
        t_coords = tsne.fit_transform(X)
        tsne_points = [
            {
                "sample_id": str(df.iloc[i]["sample_id"]),
                "participant_code": str(df.iloc[i]["participant_code"]),
                "x": round(float(t_coords[i, 0]), 4),
                "y": round(float(t_coords[i, 1]), 4),
            }
            for i in range(n_samples)
        ]

    # Limit variance curve to first 20 components for clean visualization
    limit = min(20, len(evr))
    return {
        "status": "ok",
        "n_samples": n_samples,
        "input_dim": n_features,
        "total_components_computed": max_components,
        "explained_variance_ratio": [round(float(v), 5) for v in evr[:limit]],
        "cumulative_variance": [round(float(v), 5) for v in cum[:limit]],
        "variance_2d": round(float(cum[1]), 4),
        "variance_3d": round(float(cum[2]), 4) if has_3d else None,
        "components_for_90_pct": comp_90,
        "components_for_95_pct": comp_95,
        "has_3d": has_3d,
        "points": points,
        "tsne_2d": tsne_points,
        "note": (
            "PCA projections are for exploration and visualization only. "
            "Production recognition always uses full 128-D embeddings."
        ),
    }
