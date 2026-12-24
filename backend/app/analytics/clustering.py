"""Unsupervised clustering comparison: K-Means, DBSCAN, and Agglomerative Hierarchical.

Identity labels are NEVER passed to any `.fit()` call. Known participant labels
are used exclusively post-hoc for external evaluation (ARI and NMI).
"""

from __future__ import annotations

import numpy as np
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
from sklearn.metrics import (
    adjusted_rand_score,
    davies_bouldin_score,
    normalized_mutual_info_score,
    silhouette_score,
)

from app.analytics.dataset import ExtractedDataset


def _safe_eval(X: np.ndarray, pred_labels: np.ndarray, true_labels: np.ndarray, metric: str = "cosine") -> dict:
    non_noise_mask = pred_labels != -1
    n_non_noise = int(non_noise_mask.sum())
    n_clusters = len(set(pred_labels[non_noise_mask].tolist())) if n_non_noise > 0 else 0
    noise_count = int((pred_labels == -1).sum())

    sil: float | None = None
    dbi: float | None = None
    if n_clusters >= 2 and n_non_noise > n_clusters:
        try:
            sil = round(float(silhouette_score(X[non_noise_mask], pred_labels[non_noise_mask], metric=metric)), 4)
        except Exception:
            sil = None
        try:
            dbi = round(float(davies_bouldin_score(X[non_noise_mask], pred_labels[non_noise_mask])), 4)
        except Exception:
            dbi = None

    ari: float | None = None
    nmi: float | None = None
    if len(set(true_labels.tolist())) >= 2 and n_clusters >= 1:
        try:
            ari = round(float(adjusted_rand_score(true_labels, pred_labels)), 4)
            nmi = round(float(normalized_mutual_info_score(true_labels, pred_labels)), 4)
        except Exception:
            pass

    return {
        "n_clusters": n_clusters,
        "noise_count": noise_count,
        "silhouette": sil,
        "davies_bouldin": dbi,
        "ari": ari,
        "nmi": nmi,
    }


def compute_clustering_analysis(ds: ExtractedDataset) -> dict:
    X = ds.valid_matrix
    df = ds.metadata_df
    n_samples = X.shape[0]

    if n_samples < 4:
        return {
            "status": "insufficient_data",
            "message": "At least 4 valid samples are required for unsupervised clustering comparison.",
            "n_samples": n_samples,
            "kmeans": {"sweep": [], "best_k": None, "assignments": []},
            "dbscan": {"sweep": [], "best": None, "assignments": []},
            "agglomerative": {"sweep": [], "best_k": None, "assignments": []},
        }

    true_labels = df["participant_code"].to_numpy()
    sample_ids = df["sample_id"].tolist()
    max_k = min(8, n_samples - 1)
    k_values = list(range(2, max_k + 1))

    # 1. K-Means (on L2-normalized vectors, Euclidean distance is monotonic with cosine distance)
    km_sweep: list[dict] = []
    km_labels_by_k: dict[int, np.ndarray] = {}
    for k in k_values:
        km = KMeans(n_clusters=k, n_init=10, random_state=42)
        labels = km.fit_predict(X)
        km_labels_by_k[k] = labels
        metrics = _safe_eval(X, labels, true_labels, metric="euclidean")
        km_sweep.append(
            {
                "k": k,
                "inertia": round(float(km.inertia_), 4),
                **metrics,
            }
        )

    best_km = max(
        km_sweep,
        key=lambda item: item["silhouette"] if item["silhouette"] is not None else -2.0,
    )
    best_km_labels = km_labels_by_k[best_km["k"]]

    # 2. DBSCAN (cosine metric)
    eps_values = (0.15, 0.25, 0.35, 0.45, 0.55)
    min_samples = min(3, max(2, n_samples // 10))
    db_sweep: list[dict] = []
    db_best_labels: np.ndarray | None = None
    db_best_entry: dict | None = None
    for eps in eps_values:
        db = DBSCAN(eps=eps, min_samples=min_samples, metric="cosine")
        labels = db.fit_predict(X)
        metrics = _safe_eval(X, labels, true_labels, metric="cosine")
        entry = {
            "eps": eps,
            "min_samples": min_samples,
            **metrics,
        }
        db_sweep.append(entry)
        score = entry["silhouette"] if entry["silhouette"] is not None else -2.0
        best_score = db_best_entry["silhouette"] if (db_best_entry and db_best_entry["silhouette"] is not None) else -2.0
        if db_best_entry is None or score > best_score:
            db_best_entry = entry
            db_best_labels = labels

    # 3. Agglomerative Hierarchical Clustering (cosine metric, average linkage)
    agg_sweep: list[dict] = []
    agg_labels_by_k: dict[int, np.ndarray] = {}
    for k in k_values:
        agg = AgglomerativeClustering(n_clusters=k, metric="cosine", linkage="average")
        labels = agg.fit_predict(X)
        agg_labels_by_k[k] = labels
        metrics = _safe_eval(X, labels, true_labels, metric="cosine")
        agg_sweep.append({"k": k, **metrics})

    best_agg = max(
        agg_sweep,
        key=lambda item: item["silhouette"] if item["silhouette"] is not None else -2.0,
    )
    best_agg_labels = agg_labels_by_k[best_agg["k"]]

    return {
        "status": "ok",
        "n_samples": n_samples,
        "kmeans": {
            "sweep": km_sweep,
            "best": best_km,
            "assignments": [
                {"sample_id": sid, "cluster": int(lbl)}
                for sid, lbl in zip(sample_ids, best_km_labels)
            ],
        },
        "dbscan": {
            "sweep": db_sweep,
            "best": db_best_entry,
            "assignments": [
                {"sample_id": sid, "cluster": int(lbl)}
                for sid, lbl in zip(sample_ids, db_best_labels)
            ]
            if db_best_labels is not None
            else [],
        },
        "agglomerative": {
            "sweep": agg_sweep,
            "best": best_agg,
            "assignments": [
                {"sample_id": sid, "cluster": int(lbl)}
                for sid, lbl in zip(sample_ids, best_agg_labels)
            ],
        },
        "note": (
            "Unsupervised clustering never uses participant labels during fitting. "
            "Cluster IDs are mathematical groupings, not verified identities. "
            "ARI and NMI are computed post-hoc solely for evaluation."
        ),
    }
