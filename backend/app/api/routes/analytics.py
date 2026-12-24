"""Analytics, ML experimentation, verification, and similarity API endpoints.

All endpoints read local SQLite data strictly in memory using pseudonymous IDs.
Raw 128-D embedding vectors are NEVER exposed in API responses.
"""

from __future__ import annotations

import time
from typing import Any, Callable

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from app.analytics.cache import get_analytics_cache
from app.analytics.classification import run_classification_experiments
from app.analytics.clustering import compute_clustering_analysis
from app.analytics.dataset import extract_dataset
from app.analytics.eda import (
    compute_correlations,
    compute_data_quality,
    compute_dataset_summary,
    compute_descriptive_stats,
)
from app.analytics.explorer import compute_explorer_payload
from app.analytics.features import compute_engineered_features
from app.analytics.recommendations import compute_similarity_recommendations
from app.analytics.reduction import compute_pca_projection
from app.analytics.universe import compute_sample_neighbors, compute_universe_payload
from app.analytics.verification import run_verification_evaluation
from app.core.errors import FaceprintError
from app.database.session import get_db

router = APIRouter(prefix="/analytics", tags=["analytics"])


def _cached_compute(key: str, dataset_hash: str, fn: Callable[[], Any]) -> Any:
    cache = get_analytics_cache()
    cached = cache.get(key, dataset_hash)
    if cached is not None:
        return cached
    result = fn()
    cache.set(key, dataset_hash, result)
    return result


@router.get("/summary")
def read_summary(db: Session = Depends(get_db)) -> dict:
    ds = extract_dataset(db)
    return _cached_compute("summary", ds.dataset_hash, lambda: compute_dataset_summary(ds))


@router.get("/quality")
def read_quality(db: Session = Depends(get_db)) -> dict:
    ds = extract_dataset(db)
    return _cached_compute("quality", ds.dataset_hash, lambda: compute_data_quality(ds))


@router.get("/eda")
def read_eda(db: Session = Depends(get_db)) -> dict:
    ds = extract_dataset(db)
    return _cached_compute("eda", ds.dataset_hash, lambda: compute_descriptive_stats(ds))


@router.get("/explorer")
def read_dataset_explorer(
    search: str | None = Query(default=None, max_length=80),
    participant: str | None = Query(default=None, max_length=40),
    session: str | None = Query(default=None, max_length=40),
    pose: str | None = Query(default=None, max_length=40),
    sort_by: str = Query(default="sample_id", max_length=40),
    sort_dir: str = Query(default="asc", pattern="^(asc|desc)$"),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=25, ge=1, le=200),
    stats_columns: str | None = Query(default=None, max_length=300),
    db: Session = Depends(get_db),
) -> dict:
    ds = extract_dataset(db)
    parsed_stats_cols = (
        [c.strip() for c in stats_columns.split(",") if c.strip()]
        if stats_columns
        else None
    )
    return compute_explorer_payload(
        ds,
        search=search,
        participant=participant,
        session=session,
        pose=pose,
        sort_by=sort_by,
        sort_dir=sort_dir,
        page=page,
        page_size=page_size,
        stats_columns=parsed_stats_cols,
    )


@router.get("/correlations")
def read_correlations(
    method: str = Query(default="pearson", pattern="^(pearson|spearman)$"),
    db: Session = Depends(get_db),
) -> dict:
    ds = extract_dataset(db)
    return _cached_compute(
        f"correlations:{method}",
        ds.dataset_hash,
        lambda: compute_correlations(ds, method=method),
    )


@router.get("/features")
def read_features(db: Session = Depends(get_db)) -> dict:
    ds = extract_dataset(db)
    return _cached_compute("features", ds.dataset_hash, lambda: compute_engineered_features(ds))


@router.get("/pca")
def read_pca(
    include_tsne: bool = Query(default=False),
    db: Session = Depends(get_db),
) -> dict:
    ds = extract_dataset(db)
    return _cached_compute(
        f"pca:tsne={int(include_tsne)}",
        ds.dataset_hash,
        lambda: compute_pca_projection(ds, include_tsne=include_tsne),
    )


@router.get("/clustering")
def read_clustering(db: Session = Depends(get_db)) -> dict:
    ds = extract_dataset(db)
    return _cached_compute("clustering", ds.dataset_hash, lambda: compute_clustering_analysis(ds))


@router.get("/classification")
def read_classification(db: Session = Depends(get_db)) -> dict:
    ds = extract_dataset(db)
    return _cached_compute("classification", ds.dataset_hash, lambda: run_classification_experiments(ds))


@router.get("/verification")
def read_verification(db: Session = Depends(get_db)) -> dict:
    ds = extract_dataset(db)
    return _cached_compute("verification", ds.dataset_hash, lambda: run_verification_evaluation(ds))


@router.get("/recommendations")
def read_recommendations(
    top_k: int = Query(default=5, ge=1, le=20),
    db: Session = Depends(get_db),
) -> dict:
    ds = extract_dataset(db)
    return _cached_compute(
        f"recommendations:{top_k}",
        ds.dataset_hash,
        lambda: compute_similarity_recommendations(ds, top_k=top_k),
    )


@router.get("/universe")
def read_universe(db: Session = Depends(get_db)) -> dict:
    ds = extract_dataset(db)
    return _cached_compute("universe", ds.dataset_hash, lambda: compute_universe_payload(ds))


@router.get("/universe/neighbors/{sample_id}")
def read_universe_neighbors(
    sample_id: str,
    k: int = Query(default=5, ge=1, le=20),
    db: Session = Depends(get_db),
) -> dict:
    ds = extract_dataset(db)
    result = _cached_compute(
        f"universe:neighbors:{sample_id}:{k}",
        ds.dataset_hash,
        lambda: compute_sample_neighbors(ds, sample_id, k=k),
    )
    if result is None:
        raise FaceprintError(
            "Sample not found in the current dataset.",
            code="sample_not_found",
            status_code=404,
        )
    return result


@router.post("/run")
def run_full_analysis(db: Session = Depends(get_db)) -> dict:
    """Explicitly compute and cache the full Phase 3 analytical suite."""
    t0 = time.perf_counter()
    cache = get_analytics_cache()
    cache.invalidate_all()

    ds = extract_dataset(db)
    summary = compute_dataset_summary(ds)
    quality = compute_data_quality(ds)
    eda = compute_descriptive_stats(ds)
    corr_p = compute_correlations(ds, method="pearson")
    corr_s = compute_correlations(ds, method="spearman")
    features = compute_engineered_features(ds)
    pca = compute_pca_projection(ds, include_tsne=False)
    clustering = compute_clustering_analysis(ds)
    classification = run_classification_experiments(ds)
    verification = run_verification_evaluation(ds)
    recommendations = compute_similarity_recommendations(ds, top_k=5)
    universe = compute_universe_payload(ds)

    for key, val in (
        ("summary", summary),
        ("quality", quality),
        ("eda", eda),
        ("correlations:pearson", corr_p),
        ("correlations:spearman", corr_s),
        ("features", features),
        ("pca:tsne=0", pca),
        ("clustering", clustering),
        ("classification", classification),
        ("verification", verification),
        ("recommendations:5", recommendations),
        ("universe", universe),
    ):
        cache.set(key, ds.dataset_hash, val)

    elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
    return {
        "status": "completed",
        "dataset_hash": ds.dataset_hash,
        "duration_ms": elapsed_ms,
        "summary": summary,
    }
