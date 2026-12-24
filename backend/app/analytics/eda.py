"""Exploratory data analysis, descriptive statistics, data quality, and correlation analysis."""

from __future__ import annotations

import numpy as np
import pandas as pd

from app.analytics.dataset import QUALITY_NUMERIC_COLS, ExtractedDataset

DERIVED_FROM_QUALITY_SCORE = frozenset(
    {"brightness", "contrast", "sharpness", "blur_score", "face_ratio", "center_offset_x", "center_offset_y", "detection_score"}
)


def compute_dataset_summary(ds: ExtractedDataset) -> dict:
    df = ds.metadata_df
    samples_per_participant = (
        df.groupby("participant_code").size().sort_index().astype(int).to_dict()
        if not df.empty
        else {}
    )
    samples_per_pose = (
        df.groupby("pose_category").size().sort_index().astype(int).to_dict()
        if not df.empty
        else {}
    )

    counts = list(samples_per_participant.values())
    imbalance_ratio = round(max(counts) / min(counts), 2) if counts and min(counts) > 0 else None
    spp = ds.sessions_per_participant
    eligible_2, excluded_2 = ds.partition_by_session_eligibility(min_sessions=2)
    eligible_3, _ = ds.partition_by_session_eligibility(min_sessions=3)

    return {
        "dataset_hash": ds.dataset_hash,
        "total_participants": ds.total_participants,
        "participants_with_valid_samples": ds.n_participants_with_valid,
        "total_sessions": ds.total_sessions,
        "total_raw_samples": ds.total_raw_samples,
        "total_valid_samples": ds.n_valid,
        "excluded_samples": ds.excluded_count,
        "samples_per_participant": samples_per_participant,
        "sessions_per_participant": spp,
        "min_sessions_per_participant": ds.min_sessions_per_participant,
        "cross_session_eligible_participants": eligible_2,
        "cross_session_excluded_participants": excluded_2,
        "three_session_eligible_participants": eligible_3,
        "samples_per_pose": samples_per_pose,
        "class_imbalance_ratio": imbalance_ratio,
        "readiness": {
            "eda": ds.n_valid >= 1,
            "pca_2d": ds.n_valid >= 3,
            "pca_3d": ds.n_valid >= 4,
            "clustering": ds.n_valid >= 4,
            "classification": len(eligible_2) >= 2,
            "verification": len(eligible_2) >= 2,
            "full_train_val_test": len(eligible_3) >= 2,
            "recommendations": ds.n_participants_with_valid >= 2,
        },
        "requirements": _build_missing_requirements(ds),
    }


def _build_missing_requirements(ds: ExtractedDataset) -> list[str]:
    reqs: list[str] = []
    if ds.n_valid == 0:
        reqs.append("Add your first face profile to generate real insights.")
        return reqs
    if ds.n_participants_with_valid < 2:
        reqs.append("Register at least 2 participants to compare models and explore similarity.")
        return reqs

    eligible_2, excluded_2 = ds.partition_by_session_eligibility(min_sessions=2)
    eligible_3, _ = ds.partition_by_session_eligibility(min_sessions=3)

    if len(eligible_2) < 2:
        reqs.append(
            "At least 2 participants need 2 independent enrollment sessions each "
            "to evaluate recognition and verification across sessions."
        )
    else:
        if excluded_2:
            codes = ", ".join(item["participant_code"] for item in excluded_2)
            reqs.append(
                f"{codes} currently has fewer than 2 sessions and is excluded from "
                "cross-session evaluation."
            )
        if len(eligible_3) < 2:
            reqs.append(
                "Add a third enrollment session to at least 2 participants for independent "
                "train, validation, and test splits and held-out threshold calibration."
            )
    return reqs


def compute_data_quality(ds: ExtractedDataset) -> dict:
    df = ds.metadata_df
    quality_hist = {"bins": [], "counts": []}
    if not df.empty and df["quality_score"].notna().sum() > 0:
        vals = df["quality_score"].dropna().to_numpy(dtype=np.float64)
        n_bins = min(10, max(3, int(np.sqrt(len(vals)))))
        counts, edges = np.histogram(vals, bins=n_bins, range=(0.0, 1.0))
        quality_hist = {
            "bins": [f"{edges[i]:.2f}–{edges[i+1]:.2f}" for i in range(len(counts))],
            "counts": [int(c) for c in counts],
        }

    return {
        "total_raw_samples": ds.total_raw_samples,
        "valid_samples": ds.n_valid,
        "excluded_samples": ds.excluded_count,
        "excluded_reasons": ds.excluded_reasons,
        "duplicate_exact_count": ds.duplicate_exact_count,
        "duplicate_near_count": ds.duplicate_near_count,
        "missing_values": ds.missing_values,
        "zero_variance_features": ds.zero_variance_features,
        "quality_histogram": quality_hist,
        "note": (
            "Original biometric records are never deleted during cleaning. "
            "Invalid vectors are excluded from experiments and counted above."
        ),
    }


def compute_descriptive_stats(ds: ExtractedDataset) -> dict:
    df = ds.metadata_df
    stats: dict[str, dict] = {}
    if not df.empty:
        for col in QUALITY_NUMERIC_COLS:
            if col not in df.columns:
                continue
            series = df[col].dropna()
            if series.empty:
                continue
            q1 = float(series.quantile(0.25))
            q3 = float(series.quantile(0.75))
            stats[col] = {
                "count": int(series.count()),
                "missing": int(df[col].isna().sum()),
                "mean": round(float(series.mean()), 4),
                "median": round(float(series.median()), 4),
                "std": round(float(series.std(ddof=1)) if len(series) > 1 else 0.0, 4),
                "variance": round(float(series.var(ddof=1)) if len(series) > 1 else 0.0, 4),
                "min": round(float(series.min()), 4),
                "q1": round(q1, 4),
                "q3": round(q3, 4),
                "iqr": round(q3 - q1, 4),
                "max": round(float(series.max()), 4),
            }

    observations = _generate_deterministic_observations(ds, stats)
    return {
        "features": stats,
        "observations": observations,
    }


def compute_correlations(ds: ExtractedDataset, method: str = "pearson") -> dict:
    corr_method = "spearman" if method == "spearman" else "pearson"
    df = ds.metadata_df
    cols = [
        c
        for c in ("quality_score", "brightness", "contrast", "sharpness", "face_ratio", "detection_score", "yaw", "pitch", "roll")
        if not df.empty and c in df.columns and df[c].dropna().nunique() > 1
    ]
    if len(cols) < 2 or df.shape[0] < 3:
        return {
            "method": corr_method,
            "features": cols,
            "matrix": [],
            "strong_pairs": [],
            "caveat": "At least 3 valid samples with varying feature values are required for correlation analysis.",
        }

    corr_df: pd.DataFrame = df[cols].corr(method=corr_method).fillna(0.0)
    matrix = [[round(float(val), 3) for val in row] for row in corr_df.to_numpy()]

    strong_pairs: list[dict] = []
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            val = float(corr_df.iat[i, j])
            a, b = cols[i], cols[j]
            involves_formula = (
                (a == "quality_score" and b in DERIVED_FROM_QUALITY_SCORE)
                or (b == "quality_score" and a in DERIVED_FROM_QUALITY_SCORE)
            )
            if abs(val) >= 0.35:
                strong_pairs.append(
                    {
                        "feature_a": a,
                        "feature_b": b,
                        "correlation": round(val, 3),
                        "formula_coupled": involves_formula,
                    }
                )
    strong_pairs.sort(key=lambda item: abs(item["correlation"]), reverse=True)

    return {
        "method": corr_method,
        "features": cols,
        "matrix": matrix,
        "strong_pairs": strong_pairs[:8],
        "caveat": (
            "Correlation does not imply causation. Note that quality_score is computed "
            "directly from brightness, contrast, sharpness, face size, centering, and "
            "detection confidence, so those correlations reflect the scoring formula."
        ),
    }


def _generate_deterministic_observations(ds: ExtractedDataset, stats: dict[str, dict]) -> list[str]:
    obs: list[str] = []
    if ds.n_valid == 0:
        return ["No valid samples are stored yet."]

    obs.append(
        f"Dataset contains {ds.n_valid} valid embeddings across {ds.n_participants_with_valid} "
        f"participant(s) and {ds.total_sessions} session(s)."
    )
    if "quality_score" in stats:
        qs = stats["quality_score"]
        obs.append(
            f"Sample quality scores average {qs['mean']:.2f} (median {qs['median']:.2f}, IQR {qs['iqr']:.2f})."
        )
    if "brightness" in stats:
        b = stats["brightness"]
        obs.append(
            f"Face region brightness spans {b['min']:.0f} to {b['max']:.0f} (mean {b['mean']:.0f})."
        )
    if ds.duplicate_exact_count > 0:
        obs.append(f"Detected {ds.duplicate_exact_count} exact duplicate embedding vector(s).")
    if ds.excluded_count > 0:
        obs.append(f"Excluded {ds.excluded_count} invalid record(s) from experiments without altering stored data.")
    return obs
