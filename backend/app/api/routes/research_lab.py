"""Phase 6.2 Research Lab API routes: diagnostics, reversible preprocessing, Pandas ops, EDA, experiments."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, Query
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.analytics.cache import get_analytics_cache
from app.analytics.dataset import extract_dataset
from app.analytics.research_findings import (
    compute_eda_visual_extras,
    compute_research_findings,
)
from app.analytics.research_lab import (
    apply_preprocessing_pipeline,
    compute_cleaning_diagnostics,
    compute_eda_exploration,
    compute_research_experiments,
    run_pandas_operation,
)
from app.analytics.verification import run_verification_evaluation
from app.database.session import get_db

router = APIRouter(prefix="/research-lab", tags=["research-lab"])


class PreprocessPreviewRequest(BaseModel):
    operations: list[dict[str, Any]] = Field(default_factory=list)
    preview_feature: str | None = None


class PandasDemoRequest(BaseModel):
    operation: str
    columns: list[str] | None = None
    group_by: str = "participant_code"
    value_col: str = "quality_score"
    filter_pose: str | None = None
    sort_by: str = "quality_score"
    sort_dir: str = "desc"


@router.get("/diagnostics")
def read_cleaning_diagnostics(
    outlier_feature: str = Query(default="sharpness", max_length=40),
    outlier_method: str = Query(default="iqr", pattern="^(iqr|zscore)$"),
    outlier_threshold: float = Query(default=1.5, ge=0.5, le=6.0),
    db: Session = Depends(get_db),
) -> dict:
    ds = extract_dataset(db)
    return compute_cleaning_diagnostics(
        ds,
        outlier_feature=outlier_feature,
        outlier_method=outlier_method,
        outlier_threshold=outlier_threshold,
    )


@router.post("/preprocess/preview")
def preview_preprocessing(
    payload: PreprocessPreviewRequest,
    db: Session = Depends(get_db),
) -> dict:
    ds = extract_dataset(db)
    return apply_preprocessing_pipeline(
        ds,
        payload.operations,
        preview_feature=payload.preview_feature,
    )


@router.post("/pandas-demo")
def execute_pandas_demo(
    payload: PandasDemoRequest,
    db: Session = Depends(get_db),
) -> dict:
    ds = extract_dataset(db)
    return run_pandas_operation(
        ds,
        operation=payload.operation,
        columns=payload.columns,
        group_by=payload.group_by,
        value_col=payload.value_col,
        filter_pose=payload.filter_pose,
        sort_by=payload.sort_by,
        sort_dir=payload.sort_dir,
    )


@router.get("/eda")
def read_eda_exploration(
    x_feature: str = Query(default="brightness", max_length=40),
    y_feature: str | None = Query(default="quality_score", max_length=40),
    group_by: str = Query(default="participant_code", max_length=40),
    min_quality: float | None = Query(default=None, ge=0.0, le=1.0),
    db: Session = Depends(get_db),
) -> dict:
    ds = extract_dataset(db)
    return compute_eda_exploration(
        ds,
        x_feature=x_feature,
        y_feature=y_feature,
        group_by=group_by,
        min_quality=min_quality,
    )


@router.get("/experiments")
def read_research_experiments(db: Session = Depends(get_db)) -> dict:
    ds = extract_dataset(db)
    return compute_research_experiments(ds)


@router.get("/eda-visuals")
def read_eda_visuals(db: Session = Depends(get_db)) -> dict:
    ds = extract_dataset(db)
    cache = get_analytics_cache()
    cached = cache.get("rl:eda-visuals", ds.dataset_hash)
    if cached is not None:
        return cached
    res = compute_eda_visual_extras(ds)
    cache.set("rl:eda-visuals", ds.dataset_hash, res)
    return res


@router.get("/verification")
def read_verification_visuals(db: Session = Depends(get_db)) -> dict:
    ds = extract_dataset(db)
    cache = get_analytics_cache()
    cached = cache.get("rl:verification", ds.dataset_hash)
    if cached is not None:
        return cached
    res = run_verification_evaluation(ds)
    cache.set("rl:verification", ds.dataset_hash, res)
    return res


@router.get("/findings")
def read_research_findings(db: Session = Depends(get_db)) -> dict:
    ds = extract_dataset(db)
    cache = get_analytics_cache()
    cached = cache.get("rl:findings", ds.dataset_hash)
    if cached is not None:
        return cached
    res = compute_research_findings(ds)
    cache.set("rl:findings", ds.dataset_hash, res)
    return res
