"""Session-aware supervised identity classification experiments (zero frame leakage).

Evaluates all ELIGIBLE participants (>= 2 independent enrollment sessions) without
being blocked by participants who only have 1 session. Excluded participants are
explicitly disclosed. Distinguishes two-session exploratory train/test splits from
independent three-session train/validation/test splits.

Experimental only — never modifies or replaces the live recognition engine.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from app.analytics.dataset import ExtractedDataset


class _CosineCentroidBaseline:
    """Experimental cosine-centroid baseline fitted strictly on training samples."""

    def __init__(self) -> None:
        self._classes: list[str] = []
        self._centroids: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "_CosineCentroidBaseline":
        classes = sorted(set(y.tolist()))
        cents = []
        for cls in classes:
            c = np.mean(X[y == cls], axis=0)
            n = float(np.linalg.norm(c))
            cents.append(c / n if n > 1e-8 else c)
        self._classes = classes
        self._centroids = np.stack(cents, axis=0).astype(np.float32)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self._centroids is not None
        sims = X @ self._centroids.T
        best_idx = np.argmax(sims, axis=1)
        return np.array([self._classes[i] for i in best_idx])


def _session_aware_split(
    df_elig: pd.DataFrame, eligible_min_sessions: int
) -> tuple[str, np.ndarray, np.ndarray | None, np.ndarray]:
    """Split strictly by entire enrollment session per eligible participant."""
    train_mask = np.zeros(len(df_elig), dtype=bool)
    val_mask = np.zeros(len(df_elig), dtype=bool)
    test_mask = np.zeros(len(df_elig), dtype=bool)

    for _p_code, group in df_elig.groupby("participant_code"):
        ordered_sessions = sorted(group["session_code"].unique().tolist())
        if eligible_min_sessions >= 3:
            s_train = {ordered_sessions[0]}
            s_val = {ordered_sessions[1]}
            s_test = set(ordered_sessions[2:])
            train_mask[group.index] = group["session_code"].isin(s_train).to_numpy()
            val_mask[group.index] = group["session_code"].isin(s_val).to_numpy()
            test_mask[group.index] = group["session_code"].isin(s_test).to_numpy()
        else:
            s_train = {ordered_sessions[0]}
            s_test = set(ordered_sessions[1:])
            train_mask[group.index] = group["session_code"].isin(s_train).to_numpy()
            test_mask[group.index] = group["session_code"].isin(s_test).to_numpy()

    if eligible_min_sessions >= 3:
        return "session_train_val_test", train_mask, val_mask, test_mask
    return "session_train_test", train_mask, None, test_mask


def run_classification_experiments(ds: ExtractedDataset) -> dict:
    """Evaluate classical classifiers against cosine centroid baseline on eligible participants."""
    eligible_codes, excluded_participants = ds.partition_by_session_eligibility(min_sessions=2)
    spp = ds.sessions_per_participant

    if len(eligible_codes) < 2:
        return {
            "status": "insufficient_data",
            "message": (
                "At least 2 participants with 2 independent enrollment sessions each are "
                "required for cross-session classification experiments."
            ),
            "included_participants": eligible_codes,
            "excluded_participants": excluded_participants,
            "requirements": {
                "participants_have": ds.n_participants_with_valid,
                "eligible_participants_have": len(eligible_codes),
                "participants_needed": 2,
                "min_sessions_needed": 2,
                "ideal_sessions_for_val": 3,
                "sessions_per_participant": spp,
            },
            "models": [],
        }

    # Filter strictly to eligible participants (>= 2 sessions) and reset index cleanly
    mask = ds.metadata_df["participant_code"].isin(eligible_codes).to_numpy()
    df_elig = ds.metadata_df.loc[mask].reset_index(drop=True)
    X = ds.valid_matrix[mask]
    y = df_elig["participant_code"].to_numpy()
    sessions = df_elig["session_code"].to_numpy()
    labels_sorted = sorted(set(y.tolist()))
    n_participants = len(labels_sorted)
    eligible_min_sessions = min(spp[code] for code in eligible_codes)
    is_three_session_independent = eligible_min_sessions >= 3
    evaluation_mode = (
        "three_session_independent"
        if is_three_session_independent
        else "two_session_exploratory"
    )
    evaluation_mode_label = (
        "Three-session independent train / validation / test"
        if is_three_session_independent
        else "Two-session exploratory train / test"
    )

    split_strategy, train_mask, val_mask, test_mask = _session_aware_split(
        df_elig, eligible_min_sessions
    )
    X_train, y_train = X[train_mask], y[train_mask]
    X_test, y_test = X[test_mask], y[test_mask]
    X_val = X[val_mask] if val_mask is not None else None
    y_val = y[val_mask] if val_mask is not None else None

    k_nn = min(5, max(1, len(X_train) // max(1, n_participants)))
    if k_nn % 2 == 0 and k_nn > 1:
        k_nn -= 1

    candidates = [
        ("Cosine Centroid Baseline", _CosineCentroidBaseline()),
        ("K-Nearest Neighbours", KNeighborsClassifier(n_neighbors=k_nn, metric="cosine")),
        (
            "Logistic Regression",
            Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(alpha=1.0, max_iter=500, random_state=42))]),
        ),
        (
            "Linear SVM",
            Pipeline([("scaler", StandardScaler()), ("clf", SVC(kernel="linear", C=1.0, random_state=42))]),
        ),
        (
            "Random Forest",
            RandomForestClassifier(n_estimators=100, max_depth=12, random_state=42, n_jobs=1),
        ),
    ]

    results: list[dict] = []
    for name, model in candidates:
        t0 = time.perf_counter()
        model.fit(X_train, y_train)
        train_ms = (time.perf_counter() - t0) * 1000

        train_pred = model.predict(X_train)
        train_acc = float(accuracy_score(y_train, train_pred))

        val_acc: float | None = None
        if X_val is not None and y_val is not None and len(y_val) > 0:
            val_acc = round(float(accuracy_score(y_val, model.predict(X_val))), 4)

        t1 = time.perf_counter()
        test_pred = model.predict(X_test)
        infer_ms = (time.perf_counter() - t1) * 1000

        test_acc = float(accuracy_score(y_test, test_pred))
        macro_prec = float(precision_score(y_test, test_pred, average="macro", zero_division=0))
        macro_rec = float(recall_score(y_test, test_pred, average="macro", zero_division=0))
        macro_f1 = float(f1_score(y_test, test_pred, average="macro", zero_division=0))
        cm = confusion_matrix(y_test, test_pred, labels=labels_sorted).tolist()

        per_class: dict[str, dict] = {}
        for idx, cls in enumerate(labels_sorted):
            tp = cm[idx][idx]
            row_sum = sum(cm[idx])
            col_sum = sum(cm[r][idx] for r in range(len(labels_sorted)))
            prec = tp / col_sum if col_sum > 0 else 0.0
            rec = tp / row_sum if row_sum > 0 else 0.0
            f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
            per_class[cls] = {
                "support": row_sum,
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "f1": round(f1, 4),
            }

        test_sessions = sessions[test_mask]
        test_true_sess: list[str] = []
        test_pred_sess: list[str] = []
        for s_code in sorted(set(test_sessions.tolist())):
            sm = test_sessions == s_code
            vals_true, counts_true = np.unique(y_test[sm], return_counts=True)
            vals_pred, counts_pred = np.unique(test_pred[sm], return_counts=True)
            test_true_sess.append(str(vals_true[np.argmax(counts_true)]))
            test_pred_sess.append(str(vals_pred[np.argmax(counts_pred)]))
        session_acc = float(accuracy_score(test_true_sess, test_pred_sess)) if test_true_sess else None

        ref_acc = val_acc if val_acc is not None else test_acc
        overfit_gap = round(train_acc - ref_acc, 4)

        results.append(
            {
                "name": name,
                "train_accuracy": round(train_acc, 4),
                "val_accuracy": val_acc,
                "test_accuracy": round(test_acc, 4),
                "session_level_test_accuracy": round(session_acc, 4) if session_acc is not None else None,
                "macro_precision": round(macro_prec, 4),
                "macro_recall": round(macro_rec, 4),
                "macro_f1": round(macro_f1, 4),
                "overfitting_gap": overfit_gap,
                "overfitting_warning": overfit_gap > 0.12,
                "train_duration_ms": round(train_ms, 2),
                "inference_duration_ms": round(infer_ms, 2),
                "confusion_matrix": cm,
                "per_class": per_class,
            }
        )

    limitations = (
        "Closed-set session-separated evaluation on a small local academic dataset. "
        "High accuracy on few participants does not demonstrate real-world generalization. "
        + (
            "No separate validation split exists because at least one eligible participant has "
            "only 2 sessions (exploratory train/test only)."
            if not is_three_session_independent
            else "Separate Session 1 train, Session 2 validation, and Session 3+ test splits used."
        )
    )

    return {
        "status": "ok",
        "evaluation_mode": evaluation_mode,
        "evaluation_mode_label": evaluation_mode_label,
        "split_strategy": split_strategy,
        "included_participants": eligible_codes,
        "excluded_participants": excluded_participants,
        "eligible_min_sessions": eligible_min_sessions,
        "labels": labels_sorted,
        "n_participants": n_participants,
        "train_samples": int(train_mask.sum()),
        "val_samples": int(val_mask.sum()) if val_mask is not None else 0,
        "test_samples": int(test_mask.sum()),
        "models": results,
        "limitations": limitations,
    }
