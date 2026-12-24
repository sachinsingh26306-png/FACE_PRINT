"""Content-based facial similarity recommendation engine (cosine similarity only).

Computes mathematical vector similarity between enrolled representative embeddings.
Never infers sensitive traits, kinship, personality, or identity probabilities.
"""

from __future__ import annotations

import numpy as np

from app.analytics.dataset import ExtractedDataset


def compute_similarity_recommendations(ds: ExtractedDataset, *, top_k: int = 5) -> dict:
    df = ds.metadata_df
    X = ds.valid_matrix
    if df.empty or ds.n_participants_with_valid < 2:
        return {
            "status": "insufficient_data",
            "message": "Register at least 2 participants to explore profile similarity.",
            "participants": [],
            "similarity_matrix": [],
            "recommendations": {},
        }

    codes = sorted(df["participant_code"].unique().tolist())
    reps: list[np.ndarray] = []
    for code in codes:
        mask = (df["participant_code"] == code).to_numpy()
        c = np.mean(X[mask], axis=0)
        norm = float(np.linalg.norm(c))
        reps.append((c / norm if norm > 1e-8 else c).astype(np.float32))

    rep_mat = np.stack(reps, axis=0)
    sim_mat = np.clip(rep_mat @ rep_mat.T, -1.0, 1.0)
    matrix_out = [[round(float(v), 4) for v in row] for row in sim_mat]

    effective_k = max(1, min(top_k, len(codes) - 1))
    recommendations: dict[str, list[dict]] = {}
    for i, code in enumerate(codes):
        candidates = []
        for j, other_code in enumerate(codes):
            if i == j:
                continue  # Strictly exclude self-matches
            candidates.append(
                {
                    "participant_code": other_code,
                    "display_name": ds.participant_code_to_name.get(other_code, other_code),
                    "cosine_similarity": round(float(sim_mat[i, j]), 4),
                }
            )
        candidates.sort(key=lambda item: item["cosine_similarity"], reverse=True)
        recommendations[code] = candidates[:effective_k]

    participants_meta = [
        {
            "participant_code": code,
            "display_name": ds.participant_code_to_name.get(code, code),
        }
        for code in codes
    ]

    return {
        "status": "ok",
        "top_k": effective_k,
        "participants": participants_meta,
        "similarity_matrix": matrix_out,
        "recommendations": recommendations,
        "note": (
            "Reflects mathematical cosine similarity between normalized facial feature vectors only. "
            "Does not imply probability, family relationship, or any sensitive trait."
        ),
    }
