"""Descriptive analytical feature engineering (kept strictly separate from classifier inputs)."""

from __future__ import annotations

import numpy as np

from app.analytics.dataset import ExtractedDataset


def compute_engineered_features(ds: ExtractedDataset) -> dict:
    """Compute descriptive embedding variation, centroid spread, pose and session consistency."""
    df = ds.metadata_df
    X = ds.valid_matrix
    if df.empty or X.shape[0] < 2:
        return {
            "status": "insufficient_data",
            "message": "At least 2 valid samples are required to compute variation features.",
        }

    codes = df["participant_code"].to_numpy()
    sessions = df["session_code"].to_numpy()
    unique_p = sorted(set(codes.tolist()))

    centroids: dict[str, np.ndarray] = {}
    within_participant: dict[str, dict] = {}
    for p in unique_p:
        mask = codes == p
        vecs = X[mask]
        c = np.mean(vecs, axis=0)
        c_norm = float(np.linalg.norm(c))
        if c_norm > 1e-8:
            c = c / c_norm
        centroids[p] = c

        cos_to_c = np.clip(vecs @ c, -1.0, 1.0)
        l2_to_c = np.linalg.norm(vecs - c, axis=1)
        p_df = df.loc[mask]

        # Session-to-session centroid drift (when >= 2 sessions exist)
        p_sessions = sorted(p_df["session_code"].unique().tolist())
        session_drift: float | None = None
        if len(p_sessions) >= 2:
            s_cents = []
            for s_code in p_sessions:
                sm = (codes == p) & (sessions == s_code)
                sc = np.mean(X[sm], axis=0)
                sc_n = float(np.linalg.norm(sc))
                if sc_n > 1e-8:
                    s_cents.append(sc / sc_n)
            if len(s_cents) >= 2:
                drifts = [
                    float(1.0 - np.clip(np.dot(s_cents[i], s_cents[j]), -1.0, 1.0))
                    for i in range(len(s_cents))
                    for j in range(i + 1, len(s_cents))
                ]
                session_drift = round(float(np.mean(drifts)), 4)

        within_participant[p] = {
            "sample_count": int(mask.sum()),
            "mean_cosine_to_centroid": round(float(np.mean(cos_to_c)), 4),
            "std_cosine_to_centroid": round(float(np.std(cos_to_c)), 4),
            "mean_l2_to_centroid": round(float(np.mean(l2_to_c)), 4),
            "quality_std": round(float(p_df["quality_score"].dropna().std(ddof=0)) if p_df["quality_score"].notna().sum() > 1 else 0.0, 4),
            "session_count": len(p_sessions),
            "mean_session_cosine_drift": session_drift,
        }

    # Between-participant centroid separation
    between_pairs: list[dict] = []
    for i in range(len(unique_p)):
        for j in range(i + 1, len(unique_p)):
            pa, pb = unique_p[i], unique_p[j]
            cos_val = float(np.clip(np.dot(centroids[pa], centroids[pb]), -1.0, 1.0))
            l2_val = float(np.linalg.norm(centroids[pa] - centroids[pb]))
            between_pairs.append(
                {
                    "participant_a": pa,
                    "participant_b": pb,
                    "centroid_cosine_similarity": round(cos_val, 4),
                    "centroid_l2_distance": round(l2_val, 4),
                }
            )

    # Nearest-neighbor summary (same vs different participant) capped for large datasets
    nn_same = 0
    nn_diff = 0
    nn_mean_sim: float | None = None
    redundancy_fraction: float | None = None
    if X.shape[0] <= 1000:
        sim_mat = np.clip(X @ X.T, -1.0, 1.0)
        np.fill_diagonal(sim_mat, -2.0)
        nn_idx = np.argmax(sim_mat, axis=1)
        nn_sims = sim_mat[np.arange(X.shape[0]), nn_idx]
        nn_mean_sim = round(float(np.mean(nn_sims)), 4)
        for i, j in enumerate(nn_idx):
            if codes[i] == codes[j]:
                nn_same += 1
            else:
                nn_diff += 1

        # Redundancy: fraction of same-session pairs with cosine > 0.97
        same_sess_high = 0
        same_sess_total = 0
        for i in range(X.shape[0]):
            for j in range(i + 1, X.shape[0]):
                if sessions[i] == sessions[j]:
                    same_sess_total += 1
                    if sim_mat[i, j] > 0.97:
                        same_sess_high += 1
        if same_sess_total > 0:
            redundancy_fraction = round(same_sess_high / same_sess_total, 4)

    # Pose angle consistency (std of yaw, pitch, roll per pose category)
    pose_consistency: dict[str, dict] = {}
    for pose, group in df.groupby("pose_category"):
        pose_consistency[str(pose)] = {
            "count": int(len(group)),
            "yaw_std": round(float(group["yaw"].dropna().std(ddof=0)) if group["yaw"].notna().sum() > 1 else 0.0, 2),
            "pitch_std": round(float(group["pitch"].dropna().std(ddof=0)) if group["pitch"].notna().sum() > 1 else 0.0, 2),
            "roll_std": round(float(group["roll"].dropna().std(ddof=0)) if group["roll"].notna().sum() > 1 else 0.0, 2),
        }

    return {
        "status": "ok",
        "within_participant": within_participant,
        "between_participant_centroids": between_pairs,
        "nearest_neighbor": {
            "same_participant_count": nn_same,
            "different_participant_count": nn_diff,
            "mean_similarity": nn_mean_sim,
        },
        "same_session_redundancy_rate": redundancy_fraction,
        "pose_consistency": pose_consistency,
        "leakage_note": (
            "Descriptive analytical features only. Centroid and session features are NEVER "
            "passed as inputs to supervised identity classifiers."
        ),
    }
