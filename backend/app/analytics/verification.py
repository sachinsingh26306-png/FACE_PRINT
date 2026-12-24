"""Experimental 1:1 facial verification, ROC-AUC, FAR/FRR, and EER evaluation.

Evaluates all ELIGIBLE participants (>= 2 independent enrollment sessions) without
being blocked by participants who only have 1 session. Excluded participants are
explicitly disclosed. Two-session exploratory evaluation is clearly distinguished
from independent three-session calibration and testing.

All genuine and impostor pairs are drawn strictly across INDEPENDENT enrollment
sessions (zero self-comparisons, zero duplicate pairs). Live thresholds are NOT
modified automatically.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import auc, roc_curve

from app.analytics.dataset import ExtractedDataset


def _build_cross_session_pairs(
    X: np.ndarray,
    participants: np.ndarray,
    sessions: np.ndarray,
    *,
    max_pairs_per_type: int = 2000,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate genuine (same person, diff session) and impostor (diff person, diff session) scores."""
    genuine: list[float] = []
    impostor: list[float] = []
    n = X.shape[0]

    for i in range(n):
        for j in range(i + 1, n):
            if sessions[i] == sessions[j]:
                continue
            sim = float(np.clip(np.dot(X[i], X[j]), -1.0, 1.0))
            if participants[i] == participants[j]:
                genuine.append(sim)
            else:
                impostor.append(sim)

    rng = np.random.default_rng(seed)
    g_arr = np.array(genuine, dtype=np.float32)
    im_arr = np.array(impostor, dtype=np.float32)
    if len(g_arr) > max_pairs_per_type:
        g_arr = rng.choice(g_arr, size=max_pairs_per_type, replace=False)
    if len(im_arr) > max_pairs_per_type:
        im_arr = rng.choice(im_arr, size=max_pairs_per_type, replace=False)
    return g_arr, im_arr


def _score_histogram(values: np.ndarray, n_bins: int = 20) -> dict:
    if len(values) == 0:
        return {"centers": [], "counts": []}
    counts, edges = np.histogram(values, bins=n_bins, range=(-0.5, 1.0))
    centers = [round(float((edges[i] + edges[i + 1]) * 0.5), 3) for i in range(len(counts))]
    return {"centers": centers, "counts": [int(c) for c in counts]}


def _compute_eer(genuine_scores: np.ndarray, impostor_scores: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float, float]:
    y_true = np.concatenate([np.ones(len(genuine_scores)), np.zeros(len(impostor_scores))])
    y_scores = np.concatenate([genuine_scores, impostor_scores])
    fpr, tpr, thresholds = roc_curve(y_true, y_scores)
    roc_auc = float(auc(fpr, tpr))
    fnr = 1.0 - tpr
    eer_idx = int(np.argmin(np.abs(fpr - fnr)))
    eer = float((fpr[eer_idx] + fnr[eer_idx]) * 0.5)
    eer_threshold = float(thresholds[eer_idx]) if np.isfinite(thresholds[eer_idx]) else 0.0
    return fpr, tpr, roc_auc, eer, eer_threshold


def run_verification_evaluation(ds: ExtractedDataset) -> dict:
    eligible_codes, excluded_participants = ds.partition_by_session_eligibility(min_sessions=2)
    spp = ds.sessions_per_participant

    if len(eligible_codes) < 2:
        return {
            "status": "insufficient_data",
            "message": (
                "At least 2 participants with 2 independent enrollment sessions each are "
                "required to generate cross-session genuine and impostor comparison pairs."
            ),
            "included_participants": eligible_codes,
            "excluded_participants": excluded_participants,
            "requirements": {
                "participants_have": ds.n_participants_with_valid,
                "eligible_participants_have": len(eligible_codes),
                "participants_needed": 2,
                "min_sessions_needed": 2,
                "sessions_per_participant": spp,
            },
        }

    # Filter strictly to eligible participants (>= 2 independent sessions)
    mask = ds.metadata_df["participant_code"].isin(eligible_codes).to_numpy()
    df_elig = ds.metadata_df.loc[mask].reset_index(drop=True)
    X_elig = ds.valid_matrix[mask]
    participants = df_elig["participant_code"].to_numpy()
    sessions = df_elig["session_code"].to_numpy()

    eligible_min_sessions = min(spp[code] for code in eligible_codes)
    is_three_session_independent = eligible_min_sessions >= 3
    evaluation_mode = (
        "three_session_independent"
        if is_three_session_independent
        else "two_session_exploratory"
    )
    evaluation_mode_label = (
        "Three-session independent calibration & testing"
        if is_three_session_independent
        else "Two-session exploratory evaluation"
    )

    genuine_scores, impostor_scores = _build_cross_session_pairs(X_elig, participants, sessions)
    if len(genuine_scores) == 0 or len(impostor_scores) == 0:
        return {
            "status": "insufficient_data",
            "message": "Not enough cross-session genuine or impostor pairs to compute ROC metrics.",
            "included_participants": eligible_codes,
            "excluded_participants": excluded_participants,
        }

    fpr, tpr, roc_auc, eer, eer_threshold = _compute_eer(genuine_scores, impostor_scores)

    # Independent validation calibration -> held-out test check when ALL eligible have >= 3 sessions
    independent_test: dict | None = None
    if is_three_session_independent:
        cal_mask = np.zeros(len(df_elig), dtype=bool)
        test_mask = np.zeros(len(df_elig), dtype=bool)
        for _p_code, group in df_elig.groupby("participant_code"):
            ordered = sorted(group["session_code"].unique().tolist())
            cal_sess = set(ordered[:2])
            test_sess = set(ordered[2:])
            cal_mask[group.index] = group["session_code"].isin(cal_sess).to_numpy()
            test_mask[group.index] = group["session_code"].isin(test_sess).to_numpy()

        cal_g, cal_i = _build_cross_session_pairs(
            X_elig[cal_mask], participants[cal_mask], sessions[cal_mask]
        )
        # Held-out test pairs: compare test session samples against calibration Session 1/2 samples
        test_g_list: list[float] = []
        test_i_list: list[float] = []
        cal_idx = np.where(cal_mask)[0]
        test_idx = np.where(test_mask)[0]
        for ti in test_idx:
            for ci in cal_idx:
                if sessions[ti] == sessions[ci]:
                    continue
                sim = float(np.clip(np.dot(X_elig[ti], X_elig[ci]), -1.0, 1.0))
                if participants[ti] == participants[ci]:
                    test_g_list.append(sim)
                else:
                    test_i_list.append(sim)

        if len(cal_g) > 0 and len(cal_i) > 0 and len(test_g_list) > 0 and len(test_i_list) > 0:
            _, _, cal_auc, cal_eer, cal_thr = _compute_eer(cal_g, cal_i)
            tg = np.array(test_g_list, dtype=np.float32)
            ti = np.array(test_i_list, dtype=np.float32)
            test_far = float(np.mean(ti >= cal_thr))
            test_frr = float(np.mean(tg < cal_thr))
            independent_test = {
                "calibration_sessions": "Sessions 1–2",
                "test_sessions": "Session 3+",
                "calibration_threshold": round(cal_thr, 4),
                "calibration_eer": round(cal_eer, 4),
                "calibration_roc_auc": round(cal_auc, 4),
                "test_genuine_pairs": int(len(tg)),
                "test_impostor_pairs": int(len(ti)),
                "test_far": round(test_far, 4),
                "test_frr": round(test_frr, 4),
                "test_tar": round(1.0 - test_frr, 4),
            }

    # Downsample ROC curve cleanly to <= 80 points for UI rendering
    step = max(1, len(fpr) // 80)
    roc_points = [
        {"fpr": round(float(fpr[i]), 4), "tpr": round(float(tpr[i]), 4)}
        for i in range(0, len(fpr), step)
    ]
    if roc_points[-1]["fpr"] != 1.0 or roc_points[-1]["tpr"] != 1.0:
        roc_points.append({"fpr": 1.0, "tpr": 1.0})

    tradeoff: list[dict] = []
    for thr in np.linspace(0.0, 0.90, 19):
        far = float(np.mean(impostor_scores >= thr))
        frr = float(np.mean(genuine_scores < thr))
        tradeoff.append(
            {
                "threshold": round(float(thr), 2),
                "far": round(far, 4),
                "frr": round(frr, 4),
                "tar": round(1.0 - frr, 4),
            }
        )

    note = (
        "Independent three-session calibration & testing: candidate threshold is calibrated "
        "on Sessions 1–2 and evaluated on held-out Session 3+. Live thresholds are NOT modified."
        if is_three_session_independent
        else "Two-session exploratory evaluation: no separate held-out calibration/test split is "
        "available yet, so the EER threshold shown is descriptive only. Add a 3rd session per "
        "eligible participant for independent threshold calibration and testing. "
        "Live thresholds are NOT modified automatically."
    )

    return {
        "status": "ok",
        "evaluation_mode": evaluation_mode,
        "evaluation_mode_label": evaluation_mode_label,
        "included_participants": eligible_codes,
        "excluded_participants": excluded_participants,
        "eligible_min_sessions": eligible_min_sessions,
        "genuine_pair_count": int(len(genuine_scores)),
        "impostor_pair_count": int(len(impostor_scores)),
        "n_participants": len(eligible_codes),
        "eligible_sample_count": int(len(df_elig)),
        "genuine_stats": {
            "mean": round(float(np.mean(genuine_scores)), 4),
            "std": round(float(np.std(genuine_scores)), 4),
            "min": round(float(np.min(genuine_scores)), 4),
            "max": round(float(np.max(genuine_scores)), 4),
            "histogram": _score_histogram(genuine_scores),
        },
        "impostor_stats": {
            "mean": round(float(np.mean(impostor_scores)), 4),
            "std": round(float(np.std(impostor_scores)), 4),
            "min": round(float(np.min(impostor_scores)), 4),
            "max": round(float(np.max(impostor_scores)), 4),
            "histogram": _score_histogram(impostor_scores),
        },
        "roc_auc": round(roc_auc, 4),
        "eer": round(eer, 4),
        "candidate_eer_threshold": round(eer_threshold, 4),
        "independent_test": independent_test,
        "roc_curve": roc_points,
        "threshold_tradeoff": tradeoff,
        "current_live_threshold": 0.40,
        "note": note,
    }
