"""Phase 6.2 Research Lab engine: reversible preprocessing, Pandas ops, EDA, and guided experiments.

Strictly read-only on original biometric records. Raw 128-D embeddings are NEVER exposed.
All full-dataset transformations are descriptive previews only. For supervised modeling,
transformations must always be fitted strictly on training splits.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

from app.analytics.dataset import ExtractedDataset, QUALITY_NUMERIC_COLS

CATEGORICAL_EDITABLE_COLS: tuple[str, ...] = ("pose_category",)
NUMERIC_FEATURE_COLS: tuple[str, ...] = tuple(c for c in QUALITY_NUMERIC_COLS)
ALL_PROTECTED_COLS: frozenset[str] = frozenset({"sample_id", "participant_code", "session_code", "captured_at", "is_valid"})


def _safe_float(val: Any, digits: int = 4) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
        if not math.isfinite(f):
            return None
        return round(f, digits)
    except Exception:
        return None


def _series_stats(series: pd.Series) -> dict[str, Any]:
    """Compute complete descriptive statistics, clearly reporting undefined values as None."""
    numeric = pd.to_numeric(series, errors="coerce")
    non_finite = int(np.isinf(numeric.dropna().to_numpy(dtype=np.float64)).sum()) if not numeric.dropna().empty else 0
    clean = numeric.replace([np.inf, -np.inf], np.nan).dropna()
    missing = int(numeric.isna().sum()) + non_finite

    if clean.empty:
        return {
            "count": 0,
            "missing": missing,
            "non_finite": non_finite,
            "mean": None,
            "median": None,
            "mode": None,
            "variance": None,
            "std": None,
            "q25": None,
            "q75": None,
            "iqr": None,
            "min": None,
            "max": None,
            "skewness": None,
        }

    arr = clean.to_numpy(dtype=np.float64)
    q25 = float(np.percentile(arr, 25))
    med = float(np.percentile(arr, 50))
    q75 = float(np.percentile(arr, 75))
    mode_series = clean.mode()
    mode_val = _safe_float(mode_series.iloc[0], 4) if not mode_series.empty else None
    var_val = float(np.var(arr, ddof=1)) if arr.size >= 2 else 0.0
    std_val = float(np.std(arr, ddof=1)) if arr.size >= 2 else 0.0
    skew_val = _safe_float(scipy_stats.skew(arr, bias=False), 4) if arr.size >= 3 and std_val > 1e-12 else None

    return {
        "count": int(arr.size),
        "missing": missing,
        "non_finite": non_finite,
        "mean": _safe_float(np.mean(arr), 4),
        "median": _safe_float(med, 4),
        "mode": mode_val,
        "variance": _safe_float(var_val, 4),
        "std": _safe_float(std_val, 4),
        "q25": _safe_float(q25, 4),
        "q75": _safe_float(q75, 4),
        "iqr": _safe_float(q75 - q25, 4),
        "min": _safe_float(np.min(arr), 4),
        "max": _safe_float(np.max(arr), 4),
        "skewness": skew_val,
    }


def _compute_outliers(
    df: pd.DataFrame,
    feature: str,
    method: str = "iqr",
    threshold: float = 1.5,
) -> dict[str, Any]:
    if df.empty or feature not in df.columns or feature in ALL_PROTECTED_COLS:
        return {
            "feature": feature,
            "method": method,
            "threshold": threshold,
            "flagged_count": 0,
            "total_evaluated": 0,
            "lower_bound": None,
            "upper_bound": None,
            "flagged_samples": [],
        }

    numeric = pd.to_numeric(df[feature], errors="coerce").replace([np.inf, -np.inf], np.nan)
    valid = numeric.dropna()
    if valid.size < 4:
        return {
            "feature": feature,
            "method": method,
            "threshold": threshold,
            "flagged_count": 0,
            "total_evaluated": int(valid.size),
            "lower_bound": None,
            "upper_bound": None,
            "flagged_samples": [],
            "note": "At least 4 finite observations are required for outlier detection.",
        }

    if method == "zscore":
        mean = float(valid.mean())
        std = float(valid.std(ddof=1))
        if std <= 1e-12:
            return {
                "feature": feature,
                "method": "zscore",
                "threshold": threshold,
                "flagged_count": 0,
                "total_evaluated": int(valid.size),
                "lower_bound": _safe_float(mean, 4),
                "upper_bound": _safe_float(mean, 4),
                "flagged_samples": [],
                "note": "Constant-valued feature (std = 0); no Z-score outliers exist.",
            }
        lower = mean - threshold * std
        upper = mean + threshold * std
        mask = (numeric - mean).abs() > (threshold * std)
    else:
        q25 = float(np.percentile(valid, 25))
        q75 = float(np.percentile(valid, 75))
        iqr = q75 - q25
        lower = q25 - threshold * iqr
        upper = q75 + threshold * iqr
        mask = (numeric < lower) | (numeric > upper)

    flagged_df = df.loc[mask.fillna(False)]
    flagged_samples = [
        {
            "sample_id": str(row.get("sample_id", "")),
            "participant_code": str(row.get("participant_code", "")),
            "session_code": str(row.get("session_code", "")),
            "pose_category": str(row.get("pose_category", "")),
            "value": _safe_float(row.get(feature), 4),
        }
        for _, row in flagged_df.head(50).iterrows()
    ]
    return {
        "feature": feature,
        "method": method,
        "threshold": threshold,
        "flagged_count": int(len(flagged_df)),
        "total_evaluated": int(valid.size),
        "lower_bound": _safe_float(lower, 4),
        "upper_bound": _safe_float(upper, 4),
        "flagged_samples": flagged_samples,
    }


def compute_cleaning_diagnostics(
    ds: ExtractedDataset,
    *,
    outlier_feature: str = "sharpness",
    outlier_method: str = "iqr",
    outlier_threshold: float = 1.5,
) -> dict[str, Any]:
    """Inspect missing, duplicate, invalid, non-finite, zero-variance, dtypes, and outliers."""
    df = ds.metadata_df
    dtypes_info: list[dict[str, str]] = []
    non_finite_counts: dict[str, int] = {}

    if not df.empty:
        for col in df.columns:
            if col == "is_valid":
                continue
            dtypes_info.append({"column": col, "dtype": str(df[col].dtype)})
            if col in NUMERIC_FEATURE_COLS:
                vals = pd.to_numeric(df[col], errors="coerce").dropna().to_numpy(dtype=np.float64)
                nf = int(np.sum(~np.isfinite(vals)))
                if nf > 0:
                    non_finite_counts[col] = nf

    numeric_cols = [c for c in NUMERIC_FEATURE_COLS if c in df.columns] if not df.empty else list(NUMERIC_FEATURE_COLS)
    cat_cols = [c for c in CATEGORICAL_EDITABLE_COLS if c in df.columns] if not df.empty else list(CATEGORICAL_EDITABLE_COLS)

    return {
        "status": "empty" if df.empty else "ok",
        "dataset_hash": ds.dataset_hash,
        "original_row_count": ds.n_valid,
        "raw_row_count": ds.total_raw_samples,
        "excluded_embedding_count": ds.excluded_count,
        "excluded_reasons": ds.excluded_reasons,
        "missing_values": ds.missing_values,
        "non_finite_values": non_finite_counts,
        "duplicate_exact_count": ds.duplicate_exact_count,
        "duplicate_near_count": ds.duplicate_near_count,
        "zero_variance_features": ds.zero_variance_features,
        "dtypes": dtypes_info,
        "numeric_features": numeric_cols,
        "categorical_features": cat_cols,
        "outliers": _compute_outliers(df, outlier_feature, outlier_method, outlier_threshold),
    }


def _apply_single_transform(
    series: pd.Series,
    method: str,
) -> tuple[pd.Series, str, int, str | None]:
    """Apply a mathematical transformation safely, returning (new_series, formula, affected, warning)."""
    numeric = pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan)
    valid = numeric.dropna()
    affected = int(valid.shape[0])
    if valid.empty:
        return numeric, "N/A", 0, "No finite values available for transformation."

    if method == "minmax":
        lo = float(valid.min())
        hi = float(valid.max())
        span = hi - lo
        formula = "x' = (x - min(x)) / (max(x) - min(x))"
        if span <= 1e-12:
            return valid.reindex(numeric.index).map(lambda _: 0.0), formula, affected, "Constant feature (max == min); scaled safely to 0.0."
        return (numeric - lo) / span, formula, affected, None

    if method == "zscore":
        mu = float(valid.mean())
        sigma = float(valid.std(ddof=1)) if valid.size >= 2 else 0.0
        formula = "z = (x - μ) / σ"
        if sigma <= 1e-12:
            return valid.reindex(numeric.index).map(lambda _: 0.0), formula, affected, "Constant feature (σ = 0); standardized safely to 0.0."
        return (numeric - mu) / sigma, formula, affected, None

    if method == "robust":
        med = float(np.percentile(valid, 50))
        q25 = float(np.percentile(valid, 25))
        q75 = float(np.percentile(valid, 75))
        iqr = q75 - q25
        formula = "x' = (x - median(x)) / IQR(x)"
        if iqr <= 1e-12:
            return valid.reindex(numeric.index).map(lambda _: 0.0), formula, affected, "Constant interquartile range (IQR = 0); scaled safely to 0.0."
        return (numeric - med) / iqr, formula, affected, None

    if method == "log1p":
        min_val = float(valid.min())
        if min_val < 0:
            shift = -min_val
            formula = f"x' = ln(1 + x + {shift:.3f})"
            return np.log1p(numeric + shift), formula, affected, f"Shifted non-positive values by +{shift:.3f} before ln(1+x)."
        formula = "x' = ln(1 + x)"
        return np.log1p(numeric), formula, affected, None

    raise ValueError(f"Unsupported numerical transform method: {method}")


def _histogram_bins(series: pd.Series, bins: int = 16) -> dict[str, list[float | int]]:
    clean = pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    if clean.empty:
        return {"centers": [], "counts": []}
    counts, edges = np.histogram(clean.to_numpy(dtype=np.float64), bins=bins)
    centers = [round(float((edges[i] + edges[i + 1]) / 2.0), 4) for i in range(len(counts))]
    return {"centers": centers, "counts": [int(c) for c in counts]}


def apply_preprocessing_pipeline(
    ds: ExtractedDataset,
    operations: list[dict[str, Any]],
    *,
    preview_feature: str | None = None,
) -> dict[str, Any]:
    """Apply an ordered list of reversible operations to a COPY of the validated metadata DataFrame.

    Never modifies original biometric records or embeddings.
    """
    original_df = ds.metadata_df.copy()
    working_df = original_df.copy()
    applied_log: list[dict[str, Any]] = []
    warnings: list[str] = []
    last_formula: str | None = None
    last_affected: int = 0
    active_feature = preview_feature if preview_feature in working_df.columns else "sharpness"
    encoding_preview: dict[str, Any] | None = None

    if original_df.empty:
        return {
            "status": "empty",
            "original_row_count": 0,
            "working_row_count": 0,
            "applied_operations": [],
            "warnings": ["Experimental dataset is empty."],
            "preview_feature": active_feature,
            "original_stats": _series_stats(pd.Series(dtype=float)),
            "transformed_stats": _series_stats(pd.Series(dtype=float)),
            "original_histogram": {"centers": [], "counts": []},
            "transformed_histogram": {"centers": [], "counts": []},
            "formula": None,
            "affected_samples": 0,
            "encoding_preview": None,
            "sample_rows": [],
            "descriptive_notice": (
                "Full-dataset transformations are descriptive previews only. "
                "For supervised learning, fit transformations exclusively on training data."
            ),
        }

    for idx, op in enumerate(operations):
        op_type = str(op.get("type", ""))
        feature = str(op.get("feature", ""))

        if feature in ALL_PROTECTED_COLS and op_type not in ("drop_duplicates",):
            warnings.append(f"Skipped protected identifier column '{feature}'.")
            continue

        if op_type == "impute_missing":
            strategy = str(op.get("strategy", "median"))
            if feature not in working_df.columns:
                warnings.append(f"Feature '{feature}' not found.")
                continue
            miss_count = int(working_df[feature].isna().sum())
            if strategy == "drop_rows":
                working_df = working_df.dropna(subset=[feature])
                applied_log.append({"step": idx + 1, "type": op_type, "feature": feature, "strategy": strategy, "affected": miss_count})
                last_affected = miss_count
            elif feature in NUMERIC_FEATURE_COLS and strategy in ("mean", "median"):
                num = pd.to_numeric(working_df[feature], errors="coerce")
                fill_val = float(num.mean()) if strategy == "mean" else float(num.median())
                if math.isfinite(fill_val):
                    working_df[feature] = num.fillna(fill_val)
                    applied_log.append({"step": idx + 1, "type": op_type, "feature": feature, "strategy": strategy, "fill_value": round(fill_val, 4), "affected": miss_count})
                    last_affected = miss_count
                    active_feature = feature
            elif strategy == "mode":
                modes = working_df[feature].dropna().mode()
                if not modes.empty:
                    fill_val = modes.iloc[0]
                    working_df[feature] = working_df[feature].fillna(fill_val)
                    applied_log.append({"step": idx + 1, "type": op_type, "feature": feature, "strategy": strategy, "fill_value": str(fill_val), "affected": miss_count})
                    last_affected = miss_count
            else:
                warnings.append(f"Strategy '{strategy}' is not mathematically appropriate for '{feature}'.")

        elif op_type == "drop_duplicates":
            before = len(working_df)
            subset = [c for c in ("participant_code", "session_code", "pose_category", "sharpness", "brightness", "contrast") if c in working_df.columns]
            working_df = working_df.drop_duplicates(subset=subset, keep="first")
            removed = before - len(working_df)
            applied_log.append({"step": idx + 1, "type": op_type, "removed": removed})
            last_affected = removed

        elif op_type == "drop_outliers":
            method = str(op.get("method", "iqr"))
            threshold = float(op.get("threshold", 1.5 if method == "iqr" else 3.0))
            if feature not in NUMERIC_FEATURE_COLS or feature not in working_df.columns:
                warnings.append(f"Outlier removal requires a numerical quality feature (got '{feature}').")
                continue
            info = _compute_outliers(working_df, feature, method, threshold)
            flagged_ids = {s["sample_id"] for s in info["flagged_samples"]}
            if info["flagged_count"] > len(flagged_ids):
                # Recompute mask directly so all outliers are dropped, not just first 50 preview
                num = pd.to_numeric(working_df[feature], errors="coerce").replace([np.inf, -np.inf], np.nan)
                valid = num.dropna()
                if method == "zscore":
                    mu, sigma = float(valid.mean()), float(valid.std(ddof=1))
                    mask = (num - mu).abs() > (threshold * sigma) if sigma > 1e-12 else pd.Series(False, index=working_df.index)
                else:
                    q25, q75 = float(np.percentile(valid, 25)), float(np.percentile(valid, 75))
                    iqr = q75 - q25
                    mask = (num < q25 - threshold * iqr) | (num > q75 + threshold * iqr)
                working_df = working_df.loc[~mask.fillna(False)]
            else:
                working_df = working_df[~working_df["sample_id"].isin(flagged_ids)]
            applied_log.append({"step": idx + 1, "type": op_type, "feature": feature, "method": method, "threshold": threshold, "removed": info["flagged_count"]})
            last_affected = info["flagged_count"]
            active_feature = feature

        elif op_type == "transform_feature":
            method = str(op.get("method", "minmax"))
            if feature not in NUMERIC_FEATURE_COLS or feature not in working_df.columns:
                warnings.append(f"Transformation '{method}' requires a numerical feature (got '{feature}').")
                continue
            transformed, formula, affected, warn = _apply_single_transform(working_df[feature], method)
            working_df[feature] = transformed
            last_formula = formula
            last_affected = affected
            active_feature = feature
            if warn:
                warnings.append(warn)
            applied_log.append({"step": idx + 1, "type": op_type, "feature": feature, "method": method, "formula": formula, "affected": affected})

        elif op_type == "encode_categorical":
            method = str(op.get("method", "onehot"))
            if feature not in CATEGORICAL_EDITABLE_COLS or feature not in working_df.columns:
                warnings.append(f"Categorical encoding is restricted to non-identifier categorical columns (got '{feature}').")
                continue
            if method == "label":
                categories = sorted(working_df[feature].dropna().unique().tolist())
                mapping = {cat: idx_c for idx_c, cat in enumerate(categories)}
                encoded_col = f"{feature}_code"
                working_df[encoded_col] = working_df[feature].map(mapping)
                encoding_preview = {"feature": feature, "method": "label", "mapping": mapping}
            else:
                dummies = pd.get_dummies(working_df[feature], prefix=feature, dtype=int)
                encoding_preview = {
                    "feature": feature,
                    "method": "onehot",
                    "columns": list(dummies.columns),
                    "sample_rows": dummies.head(6).to_dict(orient="records"),
                }
            applied_log.append({"step": idx + 1, "type": op_type, "feature": feature, "method": method, "affected": len(working_df)})

    orig_stats = _series_stats(original_df[active_feature]) if active_feature in original_df.columns else _series_stats(pd.Series(dtype=float))
    trans_stats = _series_stats(working_df[active_feature]) if active_feature in working_df.columns else _series_stats(pd.Series(dtype=float))

    preview_cols = [c for c in ("sample_id", "participant_code", "session_code", "pose_category", active_feature) if c in working_df.columns]
    sample_rows = []
    for _, r in working_df[preview_cols].head(12).iterrows():
        row_dict: dict[str, Any] = {}
        for c in preview_cols:
            row_dict[c] = _safe_float(r[c], 4) if c in NUMERIC_FEATURE_COLS else (None if pd.isna(r[c]) else str(r[c]))
        sample_rows.append(row_dict)

    return {
        "status": "ok",
        "original_row_count": int(len(original_df)),
        "working_row_count": int(len(working_df)),
        "removed_rows": int(len(original_df) - len(working_df)),
        "applied_operations": applied_log,
        "warnings": warnings,
        "preview_feature": active_feature,
        "original_stats": orig_stats,
        "transformed_stats": trans_stats,
        "original_histogram": _histogram_bins(original_df[active_feature]) if active_feature in original_df.columns else {"centers": [], "counts": []},
        "transformed_histogram": _histogram_bins(working_df[active_feature]) if active_feature in working_df.columns else {"centers": [], "counts": []},
        "original_values": [_safe_float(v, 4) for v in pd.to_numeric(original_df[active_feature], errors="coerce").dropna().head(400).tolist()] if active_feature in original_df.columns else [],
        "transformed_values": [_safe_float(v, 4) for v in pd.to_numeric(working_df[active_feature], errors="coerce").dropna().head(400).tolist()] if active_feature in working_df.columns else [],
        "formula": last_formula,
        "affected_samples": last_affected,
        "encoding_preview": encoding_preview,
        "sample_rows": sample_rows,
        "descriptive_notice": (
            "Full-dataset transformations are descriptive previews only. "
            "For supervised learning, fit transformations exclusively on training data."
        ),
    }


def run_pandas_operation(
    ds: ExtractedDataset,
    *,
    operation: str,
    columns: list[str] | None = None,
    group_by: str = "participant_code",
    value_col: str = "quality_score",
    filter_pose: str | None = None,
    sort_by: str = "quality_score",
    sort_dir: str = "desc",
) -> dict[str, Any]:
    """Demonstrate real Pandas DataFrame operations on the validated experimental metadata."""
    df = ds.metadata_df.copy()
    if df.empty:
        return {"status": "empty", "operation": operation, "description": "Dataset is empty.", "columns": [], "rows": []}

    descriptions = {
        "select_columns": "df[cols] — Projects the DataFrame down to a focused subset of columns.",
        "filter_rows": "df[df['pose_category'] == ...] — Filters observations matching a boolean mask.",
        "sort_rows": "df.sort_values(by=..., ascending=...) — Orders rows deterministically by a chosen feature.",
        "groupby_agg": "df.groupby(key)[col].agg(['count', 'mean', 'std', 'min', 'max']) — Summarizes groups.",
        "rank_samples": "df[col].rank(ascending=False, method='dense') — Computes ordinal ranking within the dataset.",
        "pivot_table": "pd.pivot_table(df, values=col, index='participant_code', columns='pose_category', aggfunc='mean').",
        "melt_table": "pd.melt(df, id_vars=..., value_vars=...) — Reshapes wide quality metrics into tidy long format.",
        "merge_metadata": "pd.merge(samples, participant_summary, on='participant_code') — Joins sample rows with session aggregates.",
    }

    safe_group = group_by if group_by in ("participant_code", "session_code", "pose_category") else "participant_code"
    safe_val = value_col if value_col in NUMERIC_FEATURE_COLS and value_col in df.columns else "quality_score"

    if operation == "select_columns":
        chosen = [c for c in (columns or ["sample_id", "participant_code", "pose_category", "quality_score", "sharpness"]) if c in df.columns]
        if not chosen:
            chosen = ["sample_id", "participant_code", "pose_category", "quality_score"]
        out_df = df[chosen].head(25)

    elif operation == "filter_rows":
        if filter_pose and filter_pose != "all":
            out_df = df[df["pose_category"] == filter_pose]
        else:
            out_df = df[df["pose_category"] == "front"]
        out_df = out_df[["sample_id", "participant_code", "session_code", "pose_category", "quality_score", "sharpness"]].head(25)

    elif operation == "sort_rows":
        scol = sort_by if sort_by in df.columns else "quality_score"
        out_df = df.sort_values(by=scol, ascending=(sort_dir == "asc"), na_position="last")[
            ["sample_id", "participant_code", "session_code", "pose_category", scol]
        ].head(25)

    elif operation == "groupby_agg":
        grouped = df.groupby(safe_group)[safe_val].agg(["count", "mean", "std", "min", "max"]).reset_index()
        out_df = grouped

    elif operation == "rank_samples":
        tmp = df[["sample_id", "participant_code", "session_code", "pose_category", safe_val]].copy()
        tmp["rank"] = tmp[safe_val].rank(ascending=False, method="dense")
        out_df = tmp.sort_values(by="rank").head(25)

    elif operation == "pivot_table":
        piv = pd.pivot_table(
            df,
            values=safe_val,
            index="participant_code",
            columns="pose_category",
            aggfunc="mean",
        ).reset_index()
        out_df = piv

    elif operation == "melt_table":
        val_vars = [c for c in ("brightness", "contrast", "sharpness", "quality_score") if c in df.columns]
        out_df = pd.melt(
            df.head(8),
            id_vars=["sample_id", "participant_code", "pose_category"],
            value_vars=val_vars,
            var_name="metric",
            value_name="value",
        )

    elif operation == "merge_metadata":
        summary = (
            df.groupby("participant_code")
            .agg(
                participant_sessions=("session_code", "nunique"),
                participant_avg_quality=("quality_score", "mean"),
            )
            .reset_index()
        )
        out_df = pd.merge(
            df[["sample_id", "participant_code", "session_code", "pose_category", "quality_score"]].head(20),
            summary,
            on="participant_code",
            how="left",
        )
    else:
        return {"status": "error", "message": f"Unsupported Pandas operation: {operation}", "columns": [], "rows": []}

    cols = [str(c) for c in out_df.columns]
    rows: list[dict[str, Any]] = []
    for _, r in out_df.iterrows():
        row_d: dict[str, Any] = {}
        for c in out_df.columns:
            val = r[c]
            if isinstance(val, (float, np.floating, int, np.integer)):
                row_d[str(c)] = _safe_float(val, 4) if isinstance(val, (float, np.floating)) else int(val)
            else:
                row_d[str(c)] = None if pd.isna(val) else str(val)
        rows.append(row_d)

    return {
        "status": "ok",
        "operation": operation,
        "description": descriptions.get(operation, ""),
        "row_count": int(len(rows)),
        "columns": cols,
        "rows": rows,
    }


def compute_eda_exploration(
    ds: ExtractedDataset,
    *,
    x_feature: str = "brightness",
    y_feature: str | None = "quality_score",
    group_by: str = "participant_code",
    min_quality: float | None = None,
) -> dict[str, Any]:
    """Compute interactive EDA statistics, correlations, KDE density, and chart payloads."""
    df = ds.metadata_df.copy()
    if df.empty:
        return {"status": "empty", "row_count": 0, "numeric_features": list(NUMERIC_FEATURE_COLS)}

    if min_quality is not None and "quality_score" in df.columns:
        df = df[pd.to_numeric(df["quality_score"], errors="coerce") >= min_quality]

    safe_group = group_by if group_by in ("participant_code", "session_code", "pose_category") else "participant_code"
    safe_x = x_feature if x_feature in df.columns else "brightness"
    safe_y = y_feature if (y_feature and y_feature in df.columns) else None

    x_is_num = safe_x in NUMERIC_FEATURE_COLS
    y_is_num = safe_y in NUMERIC_FEATURE_COLS if safe_y else False

    x_stats = _series_stats(df[safe_x]) if x_is_num else None
    y_stats = _series_stats(df[safe_y]) if (safe_y and y_is_num) else None

    # Correlations between x and y when both numerical
    pearson = None
    spearman = None
    if x_is_num and y_is_num and safe_y:
        pair = df[[safe_x, safe_y]].apply(pd.to_numeric, errors="coerce").dropna()
        if len(pair) >= 3:
            if float(pair[safe_x].std(ddof=1)) > 1e-12 and float(pair[safe_y].std(ddof=1)) > 1e-12:
                r_p, p_p = scipy_stats.pearsonr(pair[safe_x], pair[safe_y])
                r_s, p_s = scipy_stats.spearmanr(pair[safe_x], pair[safe_y])
                pearson = {"r": _safe_float(r_p, 4), "p_value": _safe_float(p_p, 5), "n": int(len(pair))}
                spearman = {"r": _safe_float(r_s, 4), "p_value": _safe_float(p_s, 5), "n": int(len(pair))}

    # KDE density curve for numerical x
    density: dict[str, list[float]] = {"x": [], "y": []}
    if x_is_num:
        vals = pd.to_numeric(df[safe_x], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna().to_numpy(dtype=np.float64)
        if vals.size >= 5 and float(np.std(vals, ddof=1)) > 1e-12:
            kde = scipy_stats.gaussian_kde(vals)
            grid = np.linspace(float(vals.min()), float(vals.max()), 60)
            density = {
                "x": [round(float(v), 4) for v in grid],
                "y": [round(float(v), 6) for v in kde(grid)],
            }

    # Grouped series for box/violin/bar/scatter
    groups_payload: list[dict[str, Any]] = []
    for g_name, g_df in df.groupby(safe_group):
        g_entry: dict[str, Any] = {
            "group": str(g_name),
            "count": int(len(g_df)),
        }
        if x_is_num:
            g_entry["x"] = [_safe_float(v, 4) for v in pd.to_numeric(g_df[safe_x], errors="coerce").dropna().tolist()]
        else:
            g_entry["x"] = [str(v) for v in g_df[safe_x].dropna().tolist()]
        if safe_y and y_is_num:
            g_entry["y"] = [_safe_float(v, 4) for v in pd.to_numeric(g_df[safe_y], errors="coerce").dropna().tolist()]
        if x_is_num and safe_y and y_is_num:
            pair_g = g_df[[safe_x, safe_y]].apply(pd.to_numeric, errors="coerce").dropna()
            g_entry["scatter_x"] = [_safe_float(v, 4) for v in pair_g[safe_x].tolist()]
            g_entry["scatter_y"] = [_safe_float(v, 4) for v in pair_g[safe_y].tolist()]
        groups_payload.append(g_entry)

    # Compact correlation heatmap matrix
    hm_cols = [c for c in ("quality_score", "brightness", "contrast", "sharpness", "face_ratio", "yaw", "pitch", "roll") if c in df.columns]
    corr_matrix = df[hm_cols].apply(pd.to_numeric, errors="coerce").corr(method="pearson") if hm_cols else pd.DataFrame()
    heatmap = {
        "labels": hm_cols,
        "z": [
            [_safe_float(corr_matrix.loc[r, c], 3) if (r in corr_matrix.index and c in corr_matrix.columns) else None for c in hm_cols]
            for r in hm_cols
        ],
    }

    return {
        "status": "ok",
        "row_count": int(len(df)),
        "x_feature": safe_x,
        "y_feature": safe_y,
        "group_by": safe_group,
        "x_is_numeric": x_is_num,
        "y_is_numeric": y_is_num,
        "x_stats": x_stats,
        "y_stats": y_stats,
        "pearson": pearson,
        "spearman": spearman,
        "density": density,
        "groups": groups_payload,
        "heatmap": heatmap,
        "numeric_features": [c for c in NUMERIC_FEATURE_COLS if c in df.columns],
        "categorical_features": [c for c in ("participant_code", "session_code", "pose_category") if c in df.columns],
    }


def compute_research_experiments(ds: ExtractedDataset) -> dict[str, Any]:
    """Run deterministic cross-session research experiments with strict leakage prevention.

    For every query sample belonging to session S of participant P, the reference template
    is constructed EXCLUSIVELY from other enrollment sessions of participant P (S' != S).
    """
    df = ds.metadata_df
    if df.empty:
        return {
            "status": "insufficient_data",
            "reason": "Experimental dataset is empty. Copy or enroll consented multi-session data first.",
            "experiment_a": {"status": "insufficient_data", "reason": "No valid samples available."},
            "experiment_b": {"status": "insufficient_data", "reason": "No valid samples available."},
        }

    eligible, excluded = ds.partition_by_session_eligibility(min_sessions=2)
    if not eligible:
        return {
            "status": "insufficient_data",
            "reason": (
                "At least one participant with 2 independent enrollment sessions is required "
                "to construct session-independent reference templates."
            ),
            "eligible_participants": [],
            "excluded_participants": excluded,
            "experiment_a": {
                "status": "insufficient_data",
                "reason": "Requires >= 2 independent sessions per participant (no self-comparison allowed).",
            },
            "experiment_b": {
                "status": "insufficient_data",
                "reason": "Requires >= 2 independent sessions per participant (no self-comparison allowed).",
            },
        }

    # Build leave-one-session-out cosine similarity for every sample of eligible participants
    records: list[dict[str, Any]] = []
    mat = ds.valid_matrix
    for p_code in eligible:
        p_indices = df.index[df["participant_code"] == p_code].tolist()
        sessions_list = sorted(df.loc[p_indices, "session_code"].unique().tolist())
        for query_sess in sessions_list:
            ref_indices = [i for i in p_indices if df.loc[i, "session_code"] != query_sess]
            query_indices = [i for i in p_indices if df.loc[i, "session_code"] == query_sess]
            if not ref_indices or not query_indices:
                continue
            ref_centroid = mat[ref_indices].mean(axis=0)
            ref_norm = float(np.linalg.norm(ref_centroid))
            if ref_norm <= 1e-8 or not math.isfinite(ref_norm):
                continue
            ref_centroid = (ref_centroid / ref_norm).astype(np.float32)

            sims = mat[query_indices] @ ref_centroid
            for idx_pos, row_idx in enumerate(query_indices):
                row = df.loc[row_idx]
                records.append(
                    {
                        "sample_id": str(row["sample_id"]),
                        "participant_code": p_code,
                        "session_code": str(query_sess),
                        "pose_category": str(row["pose_category"]),
                        "brightness": _safe_float(row["brightness"], 2),
                        "similarity": _safe_float(sims[idx_pos], 4),
                    }
                )

    rec_df = pd.DataFrame(records)
    if rec_df.empty:
        return {
            "status": "insufficient_data",
            "reason": "Could not construct valid cross-session reference templates.",
            "eligible_participants": eligible,
            "excluded_participants": excluded,
            "experiment_a": {"status": "insufficient_data", "reason": "Insufficient valid cross-session pairs."},
            "experiment_b": {"status": "insufficient_data", "reason": "Insufficient valid cross-session pairs."},
        }

    # --- Experiment A: Lighting (Brightness) vs Cross-Session Similarity ---
    a_df = rec_df.dropna(subset=["brightness", "similarity"])
    exp_a_pearson = None
    exp_a_spearman = None
    trend_line = None
    a_observations: list[str] = []
    if len(a_df) >= 3:
        b_vals = a_df["brightness"].to_numpy(dtype=np.float64)
        s_vals = a_df["similarity"].to_numpy(dtype=np.float64)
        if float(np.std(b_vals, ddof=1)) > 1e-12 and float(np.std(s_vals, ddof=1)) > 1e-12:
            slope, intercept = np.polyfit(b_vals, s_vals, 1)
            x_min, x_max = float(np.min(b_vals)), float(np.max(b_vals))
            trend_line = {
                "slope": _safe_float(slope, 5),
                "intercept": _safe_float(intercept, 4),
                "x": [round(x_min, 2), round(x_max, 2)],
                "y": [round(float(slope * x_min + intercept), 4), round(float(slope * x_max + intercept), 4)],
            }
            rp, pp = scipy_stats.pearsonr(b_vals, s_vals)
            rs, ps = scipy_stats.spearmanr(b_vals, s_vals)
            exp_a_pearson = {"r": _safe_float(rp, 4), "p_value": _safe_float(pp, 5)}
            exp_a_spearman = {"r": _safe_float(rs, 4), "p_value": _safe_float(ps, 5)}
            strength = "weak" if abs(rp) < 0.3 else "moderate" if abs(rp) < 0.6 else "strong"
            direction = "positive" if rp >= 0 else "negative"
            a_observations.append(
                f"Observed a {strength} {direction} linear association (Pearson r = {rp:.3f}, Spearman ρ = {rs:.3f}) "
                f"across {len(a_df)} cross-session samples from {a_df['participant_code'].nunique()} eligible participant(s)."
            )
            a_observations.append(
                "Observational correlation does not establish causation; lighting variation is confounded by capture session."
            )
    if not a_observations:
        a_observations.append("Insufficient brightness variance or sample count to estimate correlation reliably.")

    experiment_a = {
        "status": "ok",
        "title": "Lighting and facial similarity",
        "eligible_participants": eligible,
        "excluded_participants": excluded,
        "sample_count": int(len(a_df)),
        "session_count": int(a_df["session_code"].nunique()) if not a_df.empty else 0,
        "brightness_stats": _series_stats(a_df["brightness"]) if not a_df.empty else None,
        "similarity_stats": _series_stats(a_df["similarity"]) if not a_df.empty else None,
        "pearson": exp_a_pearson,
        "spearman": exp_a_spearman,
        "trend_line": trend_line,
        "points": a_df.to_dict(orient="records"),
        "observations": a_observations,
        "methodology_note": (
            "Each query sample is compared strictly against a centroid built from OTHER enrollment sessions "
            "of the same participant (leave-one-session-out). Consecutive frames are correlated and not independent participants."
        ),
    }

    # --- Experiment B: Head Pose vs Cross-Session Similarity ---
    pose_order = ("front", "left", "right", "up", "down")
    pose_stats: list[dict[str, Any]] = []
    for pose in pose_order:
        sub = rec_df[rec_df["pose_category"] == pose]["similarity"].dropna()
        if sub.empty:
            continue
        st = _series_stats(sub)
        pose_stats.append(
            {
                "pose": pose,
                **st,
                "values": [_safe_float(v, 4) for v in sub.tolist()],
            }
        )

    b_observations: list[str] = []
    if len(pose_stats) >= 2:
        sorted_poses = sorted(pose_stats, key=lambda p: p["mean"] if p["mean"] is not None else -1.0, reverse=True)
        top_p = sorted_poses[0]
        low_p = sorted_poses[-1]
        if top_p["mean"] is not None and low_p["mean"] is not None:
            diff = top_p["mean"] - low_p["mean"]
            b_observations.append(
                f"Highest mean cross-session similarity occurred for '{top_p['pose']}' ({top_p['mean']:.3f}, n={top_p['count']}) "
                f"and lowest for '{low_p['pose']}' ({low_p['mean']:.3f}, n={low_p['count']}), a difference of {diff:.3f}."
            )
            b_observations.append(
                "Pose differences reflect both facial geometry visibility and sample variation across sessions; avoid generalizing beyond this small cohort."
            )
    else:
        b_observations.append("Insufficient pose categories present to compare across head orientations.")

    experiment_b = {
        "status": "ok",
        "title": "Head pose and facial similarity",
        "eligible_participants": eligible,
        "excluded_participants": excluded,
        "sample_count": int(len(rec_df)),
        "session_count": int(rec_df["session_code"].nunique()),
        "pose_stats": pose_stats,
        "observations": b_observations,
        "methodology_note": (
            "Query samples are compared against session-independent reference centroids (no self-comparison leakage)."
        ),
    }

    return {
        "status": "ok",
        "eligible_participants": eligible,
        "excluded_participants": excluded,
        "experiment_a": experiment_a,
        "experiment_b": experiment_b,
    }
