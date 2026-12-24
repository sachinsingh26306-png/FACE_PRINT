"""Phase 6.4 Model Lab: session-aware classification, regression, prediction demo, and history.

All preprocessing, feature selection, and dimensionality reduction transformers are fitted
EXCLUSIVELY on training splits inside Scikit-learn Pipelines. No random frame splitting.
No participant IDs, session IDs, or timestamps are ever used as model input features.
"""

from __future__ import annotations

import json
import math
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif
from sklearn.linear_model import Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    mean_absolute_error,
    mean_squared_error,
    precision_recall_fscore_support,
    r2_score,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from app.analytics.dataset import ExtractedDataset

REGRESSION_FEATURES: tuple[str, ...] = (
    "brightness",
    "contrast",
    "sharpness",
    "face_ratio",
    "yaw",
    "pitch",
    "roll",
)

# In-memory cache of last trained experimental classifiers for voluntary prediction demos
_model_cache_lock = threading.Lock()
_trained_classifiers: dict[str, dict[str, Any]] = {}


def invalidate_model_lab_cache() -> None:
    with _model_cache_lock:
        _trained_classifiers.clear()


def _sf(val: Any, digits: int = 4) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
        return round(f, digits) if math.isfinite(f) else None
    except Exception:
        return None


def compute_dataset_readiness(ds: ExtractedDataset) -> dict[str, Any]:
    spp = ds.sessions_per_participant
    elig2, excl2 = ds.partition_by_session_eligibility(min_sessions=2)
    elig3, excl3 = ds.partition_by_session_eligibility(min_sessions=3)

    strategies: list[dict[str, Any]] = []
    if len(elig2) >= 2:
        strategies.append(
            {
                "id": "two_session_exploratory",
                "label": "Two-session exploratory split",
                "available": True,
                "eligible_participants": elig2,
                "note": "Session 1 train, remaining sessions held-out test (fixed parameters; exploratory).",
            }
        )
    else:
        strategies.append(
            {
                "id": "two_session_exploratory",
                "label": "Two-session exploratory split",
                "available": False,
                "eligible_participants": elig2,
                "note": "Requires at least 2 participants with >= 2 independent sessions each.",
            }
        )

    if len(elig3) >= 2:
        strategies.append(
            {
                "id": "three_session_independent",
                "label": "Three-session train / val / test split",
                "available": True,
                "eligible_participants": elig3,
                "note": "Session 1 train, Session 2 validation, Session 3+ final test.",
            }
        )
    else:
        strategies.append(
            {
                "id": "three_session_independent",
                "label": "Three-session train / val / test split",
                "available": False,
                "eligible_participants": elig3,
                "note": "Requires at least 2 participants with >= 3 independent sessions each.",
            }
        )

    return {
        "dataset_hash": ds.dataset_hash,
        "total_participants": ds.total_participants,
        "total_sessions": ds.total_sessions,
        "valid_sample_count": ds.n_valid,
        "sessions_per_participant": spp,
        "eligible_for_classification_2s": elig2,
        "excluded_for_classification_2s": excl2,
        "eligible_for_3s_and_regression": elig3,
        "excluded_for_3s_and_regression": excl3,
        "regression_available": len(elig3) >= 1,
        "strategies": strategies,
    }


def _build_session_split(
    ds: ExtractedDataset,
    *,
    require_three_sessions: bool = False,
) -> tuple[dict[str, Any] | None, str | None]:
    min_s = 3 if require_three_sessions else 2
    eligible, excluded = ds.partition_by_session_eligibility(min_sessions=min_s)
    if len(eligible) < 2:
        return None, (
            f"At least 2 participants with >= {min_s} independent sessions each are required "
            f"(found {len(eligible)} eligible)."
        )

    df = ds.metadata_df
    train_idx: list[int] = []
    val_idx: list[int] = []
    test_idx: list[int] = []

    use_val = all(ds.sessions_per_participant[p] >= 3 for p in eligible)
    for p_code in eligible:
        p_rows = df[df["participant_code"] == p_code]
        sess_sorted = sorted(p_rows["session_code"].unique().tolist())
        train_sess = {sess_sorted[0]}
        if use_val:
            val_sess = {sess_sorted[1]}
            test_sess = set(sess_sorted[2:])
        else:
            val_sess = set()
            test_sess = set(sess_sorted[1:])

        for idx in p_rows.index:
            sc = str(df.loc[idx, "session_code"])
            if sc in train_sess:
                train_idx.append(int(idx))
            elif sc in val_sess:
                val_idx.append(int(idx))
            elif sc in test_sess:
                test_idx.append(int(idx))

    if not train_idx or not test_idx:
        return None, "Could not build non-empty session-separated training and testing splits."

    return {
        "strategy": "three_session_independent" if use_val else "two_session_exploratory",
        "eligible_participants": eligible,
        "excluded_participants": excluded,
        "train_idx": train_idx,
        "val_idx": val_idx,
        "test_idx": test_idx,
        "counts": {
            "train_samples": len(train_idx),
            "val_samples": len(val_idx),
            "test_samples": len(test_idx),
            "participants": len(eligible),
        },
    }, None


def _build_preprocessing_steps(
    *,
    scaler: str,
    feature_selection: str,
    dr_method: str,
    n_components: int,
    n_train: int,
    n_features: int,
    n_classes: int,
    random_seed: int,
) -> tuple[list[tuple[str, Any]], list[str]]:
    if dr_method == "tsne":
        raise ValueError("t-SNE cannot be used for supervised classification or regression pipelines.")

    steps: list[tuple[str, Any]] = []
    warnings: list[str] = []

    if scaler == "standard":
        steps.append(("scaler", StandardScaler()))
    elif scaler == "minmax":
        steps.append(("scaler", MinMaxScaler()))
    elif scaler == "robust":
        steps.append(("scaler", RobustScaler()))

    if feature_selection == "variance_threshold":
        steps.append(("selector", VarianceThreshold(threshold=0.0)))
    elif feature_selection == "anova_f":
        k_eff = max(1, min(n_features, 32))
        steps.append(("selector", SelectKBest(score_func=f_classif, k=k_eff)))

    if dr_method == "pca":
        max_k = max(1, min(n_train - 1, n_features))
        k = max(1, min(max_k, int(n_components)))
        steps.append(("dr", PCA(n_components=k, random_state=random_seed)))
    elif dr_method == "svd":
        max_k = max(1, min(n_train - 1, n_features - 1))
        k = max(1, min(max_k, int(n_components)))
        steps.append(("dr", TruncatedSVD(n_components=k, random_state=random_seed)))
    elif dr_method == "lda":
        max_k = max(1, min(n_features, n_classes - 1))
        if n_classes >= 2:
            k = max(1, min(max_k, int(n_components)))
            steps.append(("dr", LinearDiscriminantAnalysis(n_components=k, solver="svd")))
        else:
            warnings.append("LDA skipped: requires >= 2 classes.")

    return steps, warnings


def _make_classifier(algorithm: str, params: dict[str, Any], random_seed: int):
    if algorithm == "knn":
        k = max(1, min(15, int(params.get("n_neighbors", 5))))
        metric = str(params.get("metric", "cosine"))
        weights = str(params.get("weights", "distance"))
        return KNeighborsClassifier(n_neighbors=k, metric=metric, weights=weights)

    if algorithm == "logistic_regression":
        alpha = max(0.01, min(100.0, float(params.get("alpha", 1.0))))
        return LogisticRegression(alpha=alpha, max_iter=500, random_state=random_seed)

    if algorithm == "svm":
        kernel = str(params.get("kernel", "rbf"))
        c_val = max(0.05, min(50.0, float(params.get("C", 1.0))))
        gamma = str(params.get("gamma", "scale"))
        return SVC(kernel=kernel, C=c_val, gamma=gamma, random_state=random_seed)

    if algorithm == "decision_tree":
        max_depth = params.get("max_depth", 6)
        max_depth = int(max_depth) if max_depth not in (None, "", 0) else None
        min_leaf = max(1, min(20, int(params.get("min_samples_leaf", 1))))
        return DecisionTreeClassifier(max_depth=max_depth, min_samples_leaf=min_leaf, random_state=random_seed)

    if algorithm == "random_forest":
        n_est = max(10, min(200, int(params.get("n_estimators", 80))))
        max_depth = params.get("max_depth", 8)
        max_depth = int(max_depth) if max_depth not in (None, "", 0) else None
        min_leaf = max(1, min(20, int(params.get("min_samples_leaf", 1))))
        return RandomForestClassifier(
            n_estimators=n_est,
            max_depth=max_depth,
            min_samples_leaf=min_leaf,
            random_state=random_seed,
            n_jobs=1,
        )

    raise ValueError(f"Unsupported classification algorithm: {algorithm}")


def _eval_cosine_centroid_baseline(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray | None,
    y_val: np.ndarray | None,
    X_test: np.ndarray,
    y_test: np.ndarray,
    labels: list[str],
) -> dict[str, Any]:
    t0 = time.perf_counter()
    centroids: dict[str, np.ndarray] = {}
    for lbl in labels:
        sub = X_train[y_train == lbl]
        c = sub.mean(axis=0)
        n = float(np.linalg.norm(c))
        centroids[lbl] = (c / n).astype(np.float32) if n > 1e-8 else c
    c_mat = np.stack([centroids[l] for l in labels], axis=0)
    train_ms = round((time.perf_counter() - t0) * 1000, 2)

    def _pred(X: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(X, axis=1, keepdims=True)
        norms = np.where(norms > 1e-8, norms, 1.0)
        Xn = X / norms
        sims = Xn @ c_mat.T
        idx = np.argmax(sims, axis=1)
        return np.array([labels[i] for i in idx])

    y_tr_pred = _pred(X_train)
    t_p0 = time.perf_counter()
    y_te_pred = _pred(X_test)
    pred_ms = round((time.perf_counter() - t_p0) * 1000, 2)
    y_va_pred = _pred(X_val) if (X_val is not None and len(X_val) > 0) else None

    prec, rec, f1, _ = precision_recall_fscore_support(y_test, y_te_pred, labels=labels, average="macro", zero_division=0)
    cm = confusion_matrix(y_test, y_te_pred, labels=labels).tolist()
    rep = classification_report(y_test, y_te_pred, labels=labels, output_dict=True, zero_division=0)

    return {
        "algorithm": "cosine_centroid",
        "train_accuracy": _sf(accuracy_score(y_train, y_tr_pred), 4),
        "val_accuracy": _sf(accuracy_score(y_val, y_va_pred), 4) if y_va_pred is not None else None,
        "test_accuracy": _sf(accuracy_score(y_test, y_te_pred), 4),
        "macro_precision": _sf(prec, 4),
        "macro_recall": _sf(rec, 4),
        "macro_f1": _sf(f1, 4),
        "confusion_matrix": {"labels": labels, "matrix": cm},
        "per_class_report": {l: {k: _sf(v, 4) for k, v in rep[l].items()} for l in labels if l in rep},
        "train_duration_ms": train_ms,
        "predict_duration_ms": pred_ms,
        "_model_obj": ("centroid", labels, c_mat),
    }


def train_classification_experiment(
    ds: ExtractedDataset,
    *,
    algorithm: str = "svm",
    params: dict[str, Any] | None = None,
    scaler: str = "none",
    feature_selection: str = "none",
    dr_method: str = "none",
    n_components: int = 8,
    strategy: str = "auto",
    random_seed: int = 42,
) -> dict[str, Any]:
    require_3 = strategy == "three_session_independent"
    split, err = _build_session_split(ds, require_three_sessions=require_3)
    if split is None:
        return {"status": "insufficient_data", "reason": err}

    df = ds.metadata_df
    mat = ds.valid_matrix
    train_idx, val_idx, test_idx = split["train_idx"], split["val_idx"], split["test_idx"]
    X_train, y_train = mat[train_idx], df.loc[train_idx, "participant_code"].astype(str).to_numpy()
    X_test, y_test = mat[test_idx], df.loc[test_idx, "participant_code"].astype(str).to_numpy()
    X_val = mat[val_idx] if val_idx else None
    y_val = df.loc[val_idx, "participant_code"].astype(str).to_numpy() if val_idx else None
    labels = sorted(split["eligible_participants"])

    warnings: list[str] = []
    if algorithm == "cosine_centroid":
        metrics = _eval_cosine_centroid_baseline(X_train, y_train, X_val, y_val, X_test, y_test, labels)
        model_obj = metrics.pop("_model_obj")
        if any(x != "none" for x in (scaler, feature_selection, dr_method)):
            warnings.append("Cosine centroid baseline always operates directly on L2-normalized 128-D embeddings.")
    else:
        steps, prep_warnings = _build_preprocessing_steps(
            scaler=scaler,
            feature_selection=feature_selection,
            dr_method=dr_method,
            n_components=n_components,
            n_train=len(X_train),
            n_features=X_train.shape[1],
            n_classes=len(labels),
            random_seed=random_seed,
        )
        warnings.extend(prep_warnings)
        clf = _make_classifier(algorithm, params or {}, random_seed=random_seed)
        pipe = Pipeline([*steps, ("clf", clf)])

        t0 = time.perf_counter()
        pipe.fit(X_train, y_train)
        train_ms = round((time.perf_counter() - t0) * 1000, 2)

        y_tr_pred = pipe.predict(X_train)
        t_p0 = time.perf_counter()
        y_te_pred = pipe.predict(X_test)
        pred_ms = round((time.perf_counter() - t_p0) * 1000, 2)
        y_va_pred = pipe.predict(X_val) if (X_val is not None and len(X_val) > 0) else None

        prec, rec, f1, _ = precision_recall_fscore_support(y_test, y_te_pred, labels=labels, average="macro", zero_division=0)
        cm = confusion_matrix(y_test, y_te_pred, labels=labels).tolist()
        rep = classification_report(y_test, y_te_pred, labels=labels, output_dict=True, zero_division=0)
        metrics = {
            "algorithm": algorithm,
            "train_accuracy": _sf(accuracy_score(y_train, y_tr_pred), 4),
            "val_accuracy": _sf(accuracy_score(y_val, y_va_pred), 4) if y_va_pred is not None else None,
            "test_accuracy": _sf(accuracy_score(y_test, y_te_pred), 4),
            "macro_precision": _sf(prec, 4),
            "macro_recall": _sf(rec, 4),
            "macro_f1": _sf(f1, 4),
            "confusion_matrix": {"labels": labels, "matrix": cm},
            "per_class_report": {l: {k: _sf(v, 4) for k, v in rep[l].items()} for l in labels if l in rep},
            "train_duration_ms": train_ms,
            "predict_duration_ms": pred_ms,
        }
        model_obj = ("sklearn", labels, pipe)

    # Overfitting / underfitting diagnostic
    tr_acc = metrics["train_accuracy"] or 0.0
    te_acc = metrics["test_accuracy"] or 0.0
    gap = tr_acc - te_acc
    if gap >= 0.15:
        fit_note = f"Potential overfitting: training accuracy ({tr_acc:.3f}) exceeds held-out accuracy ({te_acc:.3f}) by {gap:.3f}."
    elif tr_acc < 0.70 and te_acc < 0.70:
        fit_note = f"Potential underfitting: both training ({tr_acc:.3f}) and held-out ({te_acc:.3f}) accuracies are modest."
    else:
        fit_note = "Training and held-out accuracies are close; note that small-cohort scores do not guarantee real-world generalization."

    exp_id = f"cls-{uuid.uuid4().hex[:8]}"
    with _model_cache_lock:
        _trained_classifiers[exp_id] = {
            "dataset_hash": ds.dataset_hash,
            "algorithm": algorithm,
            "model_obj": model_obj,
        }

    return {
        "status": "ok",
        "experiment_id": exp_id,
        "dataset_hash": ds.dataset_hash,
        "mode": "classification",
        "strategy": split["strategy"],
        "exploratory_notice": (
            "Repeated interactive evaluations against the same held-out sessions are exploratory. "
            "Do not treat uncalibrated scores as verified identity or probabilities."
        ),
        "split_counts": split["counts"],
        "eligible_participants": split["eligible_participants"],
        "excluded_participants": split["excluded_participants"],
        "config": {
            "algorithm": algorithm,
            "params": params or {},
            "scaler": scaler,
            "feature_selection": feature_selection,
            "dr_method": dr_method,
            "n_components": n_components,
            "random_seed": random_seed,
        },
        "warnings": warnings,
        "fit_diagnostic": fit_note,
        **metrics,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


def compare_classification_models(
    ds: ExtractedDataset,
    *,
    scaler: str = "none",
    feature_selection: str = "none",
    dr_method: str = "none",
    n_components: int = 8,
    strategy: str = "auto",
    random_seed: int = 42,
) -> dict[str, Any]:
    algos = ["knn", "logistic_regression", "svm", "decision_tree", "random_forest", "cosine_centroid"]
    results: list[dict[str, Any]] = []
    split_info = None
    for algo in algos:
        res = train_classification_experiment(
            ds,
            algorithm=algo,
            scaler=scaler,
            feature_selection=feature_selection,
            dr_method=dr_method,
            n_components=n_components,
            strategy=strategy,
            random_seed=random_seed,
        )
        if res["status"] != "ok":
            return res
        if split_info is None:
            split_info = {
                "strategy": res["strategy"],
                "split_counts": res["split_counts"],
                "eligible_participants": res["eligible_participants"],
                "excluded_participants": res["excluded_participants"],
            }
        results.append(
            {
                "experiment_id": res["experiment_id"],
                "algorithm": algo,
                "train_accuracy": res["train_accuracy"],
                "val_accuracy": res["val_accuracy"],
                "test_accuracy": res["test_accuracy"],
                "macro_precision": res["macro_precision"],
                "macro_recall": res["macro_recall"],
                "macro_f1": res["macro_f1"],
                "train_duration_ms": res["train_duration_ms"],
                "predict_duration_ms": res["predict_duration_ms"],
            }
        )

    # Highlight best using validation accuracy when present, otherwise macro F1 (clearly declared)
    metric_used = "val_accuracy" if any(r["val_accuracy"] is not None for r in results) else "macro_f1"
    best_row = max(results, key=lambda r: (r[metric_used] if r[metric_used] is not None else -1.0))

    return {
        "status": "ok",
        "selection_metric": metric_used,
        "best_algorithm": best_row["algorithm"],
        **split_info,
        "models": results,
    }


def predict_with_experimental_classifier(
    experiment_id: str,
    embedding_vec: np.ndarray,
    expected_dataset_hash: str,
) -> dict[str, Any]:
    with _model_cache_lock:
        entry = _trained_classifiers.get(experiment_id)
    if entry is None:
        raise ValueError("Trained experimental model not found. Train a model first.")
    if entry["dataset_hash"] != expected_dataset_hash:
        raise ValueError("Experimental model is stale because participant data changed. Retrain the model.")

    t0 = time.perf_counter()
    kind, labels, obj = entry["model_obj"]
    x = embedding_vec.reshape(1, -1).astype(np.float32)

    score: float | None = None
    if kind == "centroid":
        xn = x / max(float(np.linalg.norm(x)), 1e-8)
        sims = (xn @ obj.T)[0]
        best_i = int(np.argmax(sims))
        pred = labels[best_i]
        score = _sf(sims[best_i], 4)
    else:
        pred = str(obj.predict(x)[0])
        if hasattr(obj, "decision_function"):
            df_vals = obj.decision_function(x)
            score = _sf(np.max(df_vals), 4)
        elif hasattr(obj, "predict_proba"):
            score = _sf(np.max(obj.predict_proba(x)), 4)

    return {
        "experiment_id": experiment_id,
        "algorithm": entry["algorithm"],
        "predicted_class": pred,
        "decision_score": score,
        "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
        "notice": (
            "Experimental closed-set classification only. Cannot reject unknown people, "
            "and scores are NOT probabilities or verified identities."
        ),
    }


def run_regression_experiment(
    ds: ExtractedDataset,
    *,
    algorithm: str = "ridge",
    alpha: float = 1.0,
) -> dict[str, Any]:
    """Predict cross-session cosine similarity from image quality & orientation metadata.

    Requires >= 3 independent sessions per included participant:
    - session[0]: fixed reference centroid
    - session[1]: regression training set
    - session[2:]: regression held-out test set
    """
    eligible, excluded = ds.partition_by_session_eligibility(min_sessions=3)
    if not eligible:
        return {
            "status": "insufficient_data",
            "reason": (
                "Regression requires at least 1 participant with >= 3 independent sessions "
                "(Session 1: fixed reference, Session 2: train, Session 3+: test)."
            ),
            "eligible_participants": [],
            "excluded_participants": excluded,
        }

    df = ds.metadata_df
    mat = ds.valid_matrix
    train_rows: list[dict[str, Any]] = []
    test_rows: list[dict[str, Any]] = []

    for p_code in eligible:
        p_df = df[df["participant_code"] == p_code]
        sess_sorted = sorted(p_df["session_code"].unique().tolist())
        ref_idx = p_df[p_df["session_code"] == sess_sorted[0]].index.tolist()
        tr_idx = p_df[p_df["session_code"] == sess_sorted[1]].index.tolist()
        te_idx = p_df[p_df["session_code"].isin(sess_sorted[2:])].index.tolist()

        if not ref_idx or not tr_idx or not te_idx:
            continue
        ref = mat[ref_idx].mean(axis=0)
        rn = float(np.linalg.norm(ref))
        if rn <= 1e-8:
            continue
        ref = (ref / rn).astype(np.float32)

        for target_list, indices in ((train_rows, tr_idx), (test_rows, te_idx)):
            sims = mat[indices] @ ref
            for pos, r_idx in enumerate(indices):
                row = df.loc[r_idx]
                item = {f: _sf(row[f], 5) for f in REGRESSION_FEATURES if f in df.columns}
                item["target_similarity"] = float(sims[pos])
                item["participant_code"] = p_code
                item["session_code"] = str(row["session_code"])
                target_list.append(item)

    tr_df = pd.DataFrame(train_rows).dropna(subset=list(REGRESSION_FEATURES) + ["target_similarity"])
    te_df = pd.DataFrame(test_rows).dropna(subset=list(REGRESSION_FEATURES) + ["target_similarity"])
    if len(tr_df) < 5 or len(te_df) < 3:
        return {
            "status": "insufficient_data",
            "reason": "Insufficient complete quality/orientation records across independent sessions.",
            "eligible_participants": eligible,
            "excluded_participants": excluded,
        }

    X_train = tr_df[list(REGRESSION_FEATURES)].to_numpy(dtype=np.float64)
    y_train = tr_df["target_similarity"].to_numpy(dtype=np.float64)
    X_test = te_df[list(REGRESSION_FEATURES)].to_numpy(dtype=np.float64)
    y_test = te_df["target_similarity"].to_numpy(dtype=np.float64)

    if algorithm == "linear_regression":
        reg = LinearRegression()
    elif algorithm == "ridge":
        reg = Ridge(alpha=max(0.001, float(alpha)))
    elif algorithm == "lasso":
        reg = Lasso(alpha=max(0.0001, float(alpha)), max_iter=5000)
    elif algorithm == "mean_baseline":
        reg = DummyRegressor(strategy="mean")
    else:
        raise ValueError(f"Unsupported regression algorithm: {algorithm}")

    pipe = Pipeline([("scaler", StandardScaler()), ("reg", reg)])
    t0 = time.perf_counter()
    pipe.fit(X_train, y_train)
    train_ms = round((time.perf_counter() - t0) * 1000, 2)
    y_pred = pipe.predict(X_test)

    mae = float(mean_absolute_error(y_test, y_pred))
    rmse = float(math.sqrt(mean_squared_error(y_test, y_pred)))
    r2 = float(r2_score(y_test, y_pred)) if len(y_test) >= 2 else None
    coefs = (
        {feat: _sf(c, 5) for feat, c in zip(REGRESSION_FEATURES, pipe.named_steps["reg"].coef_)}
        if hasattr(pipe.named_steps["reg"], "coef_")
        else {}
    )

    return {
        "status": "ok",
        "mode": "regression",
        "algorithm": algorithm,
        "alpha": alpha if algorithm in ("ridge", "lasso") else None,
        "eligible_participants": eligible,
        "excluded_participants": excluded,
        "split_counts": {"train_samples": len(tr_df), "test_samples": len(te_df)},
        "mae": _sf(mae, 5),
        "rmse": _sf(rmse, 5),
        "r2": _sf(r2, 5),
        "train_duration_ms": train_ms,
        "coefficients": coefs,
        "points": [
            {"actual": _sf(a, 4), "predicted": _sf(p, 4), "residual": _sf(a - p, 4)}
            for a, p in zip(y_test, y_pred)
        ],
        "limitation_note": (
            "Small-cohort exploratory regression (Session 1 reference, Session 2 train, Session 3+ test). "
            "Negative R² indicates the model performed worse than predicting the constant mean."
        ),
    }


def compare_regression_models(ds: ExtractedDataset, *, alpha: float = 1.0) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    meta = None
    for algo in ("mean_baseline", "linear_regression", "ridge", "lasso"):
        res = run_regression_experiment(ds, algorithm=algo, alpha=alpha)
        if res["status"] != "ok":
            return res
        if meta is None:
            meta = {
                "eligible_participants": res["eligible_participants"],
                "excluded_participants": res["excluded_participants"],
                "split_counts": res["split_counts"],
            }
        rows.append(
            {
                "algorithm": algo,
                "mae": res["mae"],
                "rmse": res["rmse"],
                "r2": res["r2"],
                "train_duration_ms": res["train_duration_ms"],
            }
        )
    return {"status": "ok", **meta, "models": rows}


def append_experiment_history(data_dir: Path, record: dict[str, Any]) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    path = data_dir / "experiment_history.json"
    history: list[dict[str, Any]] = []
    if path.is_file():
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(loaded, list):
                history = loaded
        except Exception:
            history = []
    # Keep only concise aggregate metadata — NEVER embeddings or images
    summary = {
        "experiment_id": record.get("experiment_id") or f"exp-{uuid.uuid4().hex[:8]}",
        "dataset_hash": record.get("dataset_hash"),
        "mode": record.get("mode"),
        "algorithm": record.get("algorithm"),
        "strategy": record.get("strategy"),
        "test_accuracy": record.get("test_accuracy"),
        "macro_f1": record.get("macro_f1"),
        "mae": record.get("mae"),
        "rmse": record.get("rmse"),
        "r2": record.get("r2"),
        "train_duration_ms": record.get("train_duration_ms"),
        "timestamp": record.get("timestamp") or datetime.now(timezone.utc).isoformat(),
    }
    history.insert(0, summary)
    path.write_text(json.dumps(history[:40], indent=2), encoding="utf-8")


def read_experiment_history(data_dir: Path, current_dataset_hash: str) -> list[dict[str, Any]]:
    path = data_dir / "experiment_history.json"
    if not path.is_file():
        return []
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(loaded, list):
            return []
        return [{**item, "stale": item.get("dataset_hash") != current_dataset_hash} for item in loaded]
    except Exception:
        return []
