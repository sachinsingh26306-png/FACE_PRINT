"""Dataset Explorer backend service reusing Phase 3 extract_dataset() with Pandas & NumPy.

Strictly exposes pseudonymous metadata only — raw 128-D biometric embeddings are never
returned or exported.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from app.analytics.dataset import ExtractedDataset, QUALITY_NUMERIC_COLS

EXPLORER_COLUMNS: tuple[dict[str, Any], ...] = (
    {"key": "sample_id", "label": "Sample ID", "type": "categorical", "default_visible": True},
    {"key": "participant_code", "label": "Participant", "type": "categorical", "default_visible": True},
    {"key": "session_code", "label": "Session", "type": "categorical", "default_visible": True},
    {"key": "pose_category", "label": "Head pose", "type": "categorical", "default_visible": True},
    {"key": "brightness", "label": "Brightness", "type": "numerical", "default_visible": True},
    {"key": "contrast", "label": "Contrast", "type": "numerical", "default_visible": True},
    {"key": "sharpness", "label": "Sharpness", "type": "numerical", "default_visible": True},
    {"key": "yaw", "label": "Yaw", "type": "numerical", "default_visible": True},
    {"key": "pitch", "label": "Pitch", "type": "numerical", "default_visible": True},
    {"key": "roll", "label": "Roll", "type": "numerical", "default_visible": True},
    {"key": "detection_score", "label": "Detection score", "type": "numerical", "default_visible": True},
    {"key": "quality_score", "label": "Quality score", "type": "numerical", "default_visible": True},
    {"key": "blur_score", "label": "Blur score", "type": "numerical", "default_visible": False},
    {"key": "face_ratio", "label": "Face ratio", "type": "numerical", "default_visible": False},
    {"key": "raw_norm", "label": "Raw norm", "type": "numerical", "default_visible": False},
    {"key": "l2_norm", "label": "L2 norm", "type": "numerical", "default_visible": False},
)

ALLOWED_SORT_COLS: set[str] = {c["key"] for c in EXPLORER_COLUMNS}
NUMERIC_COL_KEYS: list[str] = [c["key"] for c in EXPLORER_COLUMNS if c["type"] == "numerical"]
CATEGORICAL_COL_KEYS: list[str] = [c["key"] for c in EXPLORER_COLUMNS if c["type"] == "categorical"]


def _clean_float(val: Any, digits: int = 4) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
        if not math.isfinite(f):
            return None
        return round(f, digits)
    except Exception:
        return None


def compute_explorer_payload(
    ds: ExtractedDataset,
    *,
    search: str | None = None,
    participant: str | None = None,
    session: str | None = None,
    pose: str | None = None,
    sort_by: str = "sample_id",
    sort_dir: str = "asc",
    page: int = 1,
    page_size: int = 25,
    stats_columns: list[str] | None = None,
) -> dict:
    """Return Dataset Explorer overview, filtered/sorted/paginated rows, and descriptive stats."""
    df = ds.metadata_df.copy()

    # Available filter values come from the full valid dataset
    avail_participants = sorted(df["participant_code"].dropna().unique().tolist()) if not df.empty else []
    avail_sessions = sorted(df["session_code"].dropna().unique().tolist()) if not df.empty else []
    avail_poses = sorted(df["pose_category"].dropna().unique().tolist()) if not df.empty else []

    class_distribution = []
    pose_distribution = []
    if not df.empty:
        counts = df.groupby("participant_code").size().sort_index()
        sess_counts = df.groupby("participant_code")["session_code"].nunique()
        for code, cnt in counts.items():
            class_distribution.append(
                {
                    "participant_code": str(code),
                    "sample_count": int(cnt),
                    "session_count": int(sess_counts.get(code, 0)),
                    "share": round(float(cnt) / max(1, len(df)), 4),
                }
            )
        p_counts = df.groupby("pose_category").size().sort_index()
        for pose_name, cnt in p_counts.items():
            pose_distribution.append(
                {
                    "pose_category": str(pose_name),
                    "sample_count": int(cnt),
                    "share": round(float(cnt) / max(1, len(df)), 4),
                }
            )

    # Apply metadata overview counts across the complete valid table (no raw embedding vectors)
    feature_cols = [c["key"] for c in EXPLORER_COLUMNS if c["key"] in df.columns] if not df.empty else [c["key"] for c in EXPLORER_COLUMNS]
    invalid_values = sum(ds.excluded_reasons.values())
    missing_total = sum(ds.missing_values.values())

    overview = {
        "participant_count": ds.total_participants,
        "session_count": ds.total_sessions,
        "total_raw_samples": ds.total_raw_samples,
        "valid_sample_count": ds.n_valid,
        "excluded_count": ds.excluded_count,
        "excluded_reasons": ds.excluded_reasons,
        "dataset_shape": [int(ds.n_valid), len(feature_cols)],
        "feature_count": len(feature_cols),
        "numerical_features": [c for c in NUMERIC_COL_KEYS if c in feature_cols],
        "categorical_features": [c for c in CATEGORICAL_COL_KEYS if c in feature_cols],
        "numerical_count": len([c for c in NUMERIC_COL_KEYS if c in feature_cols]),
        "categorical_count": len([c for c in CATEGORICAL_COL_KEYS if c in feature_cols]),
        "missing_values": ds.missing_values,
        "missing_total": int(missing_total),
        "duplicate_exact_count": int(ds.duplicate_exact_count),
        "duplicate_near_count": int(ds.duplicate_near_count),
        "invalid_values": int(invalid_values),
        "zero_variance_features": ds.zero_variance_features,
        "class_distribution": class_distribution,
        "pose_distribution": pose_distribution,
    }

    if df.empty:
        return {
            "status": "empty",
            "overview": overview,
            "available_filters": {
                "participants": [],
                "sessions": [],
                "poses": [],
            },
            "columns": list(EXPLORER_COLUMNS),
            "rows": [],
            "pagination": {
                "page": 1,
                "page_size": page_size,
                "total_filtered": 0,
                "total_pages": 0,
            },
            "descriptive_stats": [],
            "privacy_notice": "Raw 128-dimensional biometric embeddings remain private on the backend.",
        }

    # Filtering
    if participant and participant != "all":
        df = df[df["participant_code"] == participant]
    if session and session != "all":
        df = df[df["session_code"] == session]
    if pose and pose != "all":
        df = df[df["pose_category"] == pose]
    if search and search.strip():
        needle = search.strip().lower()
        mask = (
            df["sample_id"].astype(str).str.lower().str.contains(needle, regex=False)
            | df["participant_code"].astype(str).str.lower().str.contains(needle, regex=False)
            | df["session_code"].astype(str).str.lower().str.contains(needle, regex=False)
            | df["pose_category"].astype(str).str.lower().str.contains(needle, regex=False)
        )
        df = df[mask]

    # Sorting
    safe_sort = sort_by if sort_by in ALLOWED_SORT_COLS and sort_by in df.columns else "sample_id"
    ascending = sort_dir.lower() != "desc"
    df = df.sort_values(by=safe_sort, ascending=ascending, na_position="last", kind="mergesort")

    total_filtered = int(len(df))
    safe_page_size = max(1, min(200, int(page_size)))
    total_pages = max(1, math.ceil(total_filtered / safe_page_size)) if total_filtered > 0 else 0
    safe_page = max(1, min(total_pages, int(page))) if total_pages > 0 else 1

    # Descriptive statistics computed with Pandas/NumPy on the filtered subset
    selected_stats_cols = [
        col for col in (stats_columns or ["quality_score", "brightness", "contrast", "sharpness", "yaw", "pitch"])
        if col in QUALITY_NUMERIC_COLS and col in df.columns
    ]
    descriptive_stats: list[dict] = []
    for col in selected_stats_cols:
        series = pd.to_numeric(df[col], errors="coerce")
        valid = series.dropna()
        miss = int(series.isna().sum())
        if valid.empty:
            descriptive_stats.append(
                {
                    "feature": col,
                    "count": 0,
                    "missing": miss,
                    "mean": None,
                    "std": None,
                    "min": None,
                    "q25": None,
                    "median": None,
                    "q75": None,
                    "max": None,
                    "iqr": None,
                }
            )
            continue

        q25 = float(np.percentile(valid, 25))
        median = float(np.percentile(valid, 50))
        q75 = float(np.percentile(valid, 75))
        descriptive_stats.append(
            {
                "feature": col,
                "count": int(valid.shape[0]),
                "missing": miss,
                "mean": _clean_float(valid.mean(), 3),
                "std": _clean_float(valid.std(ddof=1), 3) if valid.shape[0] >= 2 else 0.0,
                "min": _clean_float(valid.min(), 3),
                "q25": _clean_float(q25, 3),
                "median": _clean_float(median, 3),
                "q75": _clean_float(q75, 3),
                "max": _clean_float(valid.max(), 3),
                "iqr": _clean_float(q75 - q25, 3),
            }
        )

    # Paginate rows strictly after filtering/sorting
    start = (safe_page - 1) * safe_page_size
    page_df = df.iloc[start : start + safe_page_size]
    rows: list[dict] = []
    for _, r in page_df.iterrows():
        row_obj: dict[str, Any] = {}
        for col in EXPLORER_COLUMNS:
            key = col["key"]
            if key not in page_df.columns:
                row_obj[key] = None
            elif col["type"] == "numerical":
                digits = 3 if key in ("quality_score", "detection_score", "blur_score", "face_ratio", "l2_norm") else 2
                row_obj[key] = _clean_float(r[key], digits=digits)
            else:
                val = r[key]
                row_obj[key] = None if pd.isna(val) else str(val)
        rows.append(row_obj)

    return {
        "status": "ok",
        "overview": overview,
        "available_filters": {
            "participants": avail_participants,
            "sessions": avail_sessions,
            "poses": avail_poses,
        },
        "columns": list(EXPLORER_COLUMNS),
        "rows": rows,
        "pagination": {
            "page": safe_page,
            "page_size": safe_page_size,
            "total_filtered": total_filtered,
            "total_pages": total_pages,
        },
        "descriptive_stats": descriptive_stats,
        "privacy_notice": "Raw 128-dimensional biometric embeddings remain private on the backend.",
    }
