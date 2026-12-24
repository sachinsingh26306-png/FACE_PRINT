"""Phase 6.3 API routes: feature extraction, selection, interactions, DR suite, pipeline config."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, Query
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.analytics.cache import get_analytics_cache
from app.analytics.dataset import extract_dataset
from app.analytics.feature_lab import (
    compare_dr_algorithms,
    compute_feature_extraction_overview,
    compute_feature_selection,
    compute_interaction_features,
    load_pipeline_config,
    run_dimensionality_reduction,
    save_pipeline_config,
)
from app.core.config import get_settings
from app.core.errors import FaceprintError
from app.database.session import get_db

router = APIRouter(prefix="/feature-lab", tags=["feature-lab"])


class FeatureSelectionRequest(BaseModel):
    method: str = "variance_threshold"
    manual_features: list[str] | None = None
    variance_threshold: float = 0.01
    correlation_threshold: float = 0.85
    top_k: int = 6


class DimensionalityRequest(BaseModel):
    algorithm: str = "pca"
    n_components: int = Field(default=3, ge=1, le=128)
    perplexity: float = Field(default=15.0, ge=2.0, le=100.0)
    random_state: int = 42


class PipelineConfigRequest(BaseModel):
    feature_selection_method: str = "variance_threshold"
    preprocessing_method: str = "none"
    dr_method: str = "pca"
    n_components: int = Field(default=3, ge=1, le=128)
    random_seed: int = 42


@router.get("/extraction")
def read_feature_extraction(db: Session = Depends(get_db)) -> dict:
    ds = extract_dataset(db)
    cache = get_analytics_cache()
    cached = cache.get("fe:extraction", ds.dataset_hash)
    if cached is not None:
        return cached
    res = compute_feature_extraction_overview(ds)
    cache.set("fe:extraction", ds.dataset_hash, res)
    return res


@router.post("/selection")
def run_feature_selection(payload: FeatureSelectionRequest, db: Session = Depends(get_db)) -> dict:
    ds = extract_dataset(db)
    try:
        return compute_feature_selection(
            ds,
            method=payload.method,
            manual_features=payload.manual_features,
            variance_threshold=payload.variance_threshold,
            correlation_threshold=payload.correlation_threshold,
            top_k=payload.top_k,
        )
    except ValueError as exc:
        raise FaceprintError(str(exc), code="invalid_selection_config", status_code=400) from exc


@router.get("/interactions")
def read_interaction_features(db: Session = Depends(get_db)) -> dict:
    ds = extract_dataset(db)
    return compute_interaction_features(ds)


@router.post("/reduce")
def run_reduction(payload: DimensionalityRequest, db: Session = Depends(get_db)) -> dict:
    ds = extract_dataset(db)
    cache = get_analytics_cache()
    ckey = f"fe:dr:{payload.algorithm}:{payload.n_components}:{payload.perplexity}:{payload.random_state}"
    cached = cache.get(ckey, ds.dataset_hash)
    if cached is not None:
        return cached
    try:
        res = run_dimensionality_reduction(
            ds,
            algorithm=payload.algorithm,
            n_components=payload.n_components,
            perplexity=payload.perplexity,
            random_state=payload.random_state,
        )
    except ValueError as exc:
        raise FaceprintError(str(exc), code="invalid_dr_config", status_code=400) from exc
    cache.set(ckey, ds.dataset_hash, res)
    return res


@router.get("/compare")
def compare_algorithms(
    n_components: int = Query(default=2, ge=1, le=20),
    perplexity: float = Query(default=15.0, ge=2.0, le=100.0),
    random_state: int = Query(default=42),
    db: Session = Depends(get_db),
) -> dict:
    ds = extract_dataset(db)
    cache = get_analytics_cache()
    ckey = f"fe:cmp:{n_components}:{perplexity}:{random_state}"
    cached = cache.get(ckey, ds.dataset_hash)
    if cached is not None:
        return cached
    res = compare_dr_algorithms(
        ds,
        n_components=n_components,
        perplexity=perplexity,
        random_state=random_state,
    )
    cache.set(ckey, ds.dataset_hash, res)
    return res


@router.get("/pipeline-config")
def read_pipeline_config(db: Session = Depends(get_db)) -> dict:
    settings = get_settings()
    ds = extract_dataset(db)
    cfg = load_pipeline_config(settings.data_dir)
    return {**cfg, "current_dataset_hash": ds.dataset_hash}


@router.post("/pipeline-config")
def write_pipeline_config(payload: PipelineConfigRequest, db: Session = Depends(get_db)) -> dict:
    settings = get_settings()
    ds = extract_dataset(db)
    saved = save_pipeline_config(
        settings.data_dir,
        {**payload.model_dump(), "dataset_version": ds.dataset_hash},
    )
    return saved
