"""Phase 6.4 API routes: Model Lab readiness, classification, regression, prediction demo, history."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, File, Form, Query, UploadFile
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.analytics.dataset import extract_dataset
from app.analytics.model_lab import (
    append_experiment_history,
    compare_classification_models,
    compare_regression_models,
    compute_dataset_readiness,
    predict_with_experimental_classifier,
    read_experiment_history,
    run_regression_experiment,
    train_classification_experiment,
)
from app.core.config import get_settings
from app.core.errors import FaceprintError
from app.database.session import get_db
from app.vision.pipeline import decode_image_bytes, get_vision_pipeline, resize_for_inference

router = APIRouter(prefix="/model-lab", tags=["model-lab"])


class TrainClassificationRequest(BaseModel):
    algorithm: str = "svm"
    params: dict[str, Any] = Field(default_factory=dict)
    scaler: str = "none"
    feature_selection: str = "none"
    dr_method: str = "none"
    n_components: int = Field(default=8, ge=1, le=64)
    strategy: str = "auto"
    random_seed: int = 42


class RegressionRequest(BaseModel):
    algorithm: str = "ridge"
    alpha: float = Field(default=1.0, ge=0.0001, le=100.0)


@router.get("/readiness")
def read_readiness(db: Session = Depends(get_db)) -> dict:
    ds = extract_dataset(db)
    return compute_dataset_readiness(ds)


@router.post("/train/classification")
def train_classification(payload: TrainClassificationRequest, db: Session = Depends(get_db)) -> dict:
    ds = extract_dataset(db)
    settings = get_settings()
    try:
        res = train_classification_experiment(
            ds,
            algorithm=payload.algorithm,
            params=payload.params,
            scaler=payload.scaler,
            feature_selection=payload.feature_selection,
            dr_method=payload.dr_method,
            n_components=payload.n_components,
            strategy=payload.strategy,
            random_seed=payload.random_seed,
        )
    except ValueError as exc:
        raise FaceprintError(str(exc), code="invalid_model_config", status_code=400) from exc

    if res.get("status") == "ok":
        append_experiment_history(settings.data_dir, res)
    return res


@router.post("/compare/classification")
def compare_classification(payload: TrainClassificationRequest, db: Session = Depends(get_db)) -> dict:
    ds = extract_dataset(db)
    try:
        return compare_classification_models(
            ds,
            scaler=payload.scaler,
            feature_selection=payload.feature_selection,
            dr_method=payload.dr_method,
            n_components=payload.n_components,
            strategy=payload.strategy,
            random_seed=payload.random_seed,
        )
    except ValueError as exc:
        raise FaceprintError(str(exc), code="invalid_model_config", status_code=400) from exc


@router.post("/train/regression")
def train_regression(payload: RegressionRequest, db: Session = Depends(get_db)) -> dict:
    ds = extract_dataset(db)
    settings = get_settings()
    try:
        res = run_regression_experiment(ds, algorithm=payload.algorithm, alpha=payload.alpha)
    except ValueError as exc:
        raise FaceprintError(str(exc), code="invalid_regression_config", status_code=400) from exc

    if res.get("status") == "ok":
        append_experiment_history(settings.data_dir, {**res, "dataset_hash": ds.dataset_hash})
    return res


@router.get("/compare/regression")
def compare_regression(
    alpha: float = Query(default=1.0, ge=0.0001, le=100.0),
    db: Session = Depends(get_db),
) -> dict:
    ds = extract_dataset(db)
    return compare_regression_models(ds, alpha=alpha)


@router.post("/predict")
async def predict_experimental(
    experiment_id: str = Form(...),
    image: UploadFile = File(...),
    db: Session = Depends(get_db),
) -> dict:
    raw = await image.read()
    frame = decode_image_bytes(raw)
    if frame is None:
        raise FaceprintError("Could not decode uploaded image.", code="invalid_image", status_code=400)
    frame = resize_for_inference(frame, max_width=640, max_height=480)
    pipeline = get_vision_pipeline()
    faces = pipeline.detector.detect(frame)
    if len(faces) != 1:
        raise FaceprintError(
            f"Expected exactly 1 face for prediction demo (detected {len(faces)}).",
            code="invalid_face_count",
            status_code=400,
        )
    emb = pipeline.embedder.extract(frame, faces[0])
    ds = extract_dataset(db)
    try:
        return predict_with_experimental_classifier(experiment_id, emb.vector, ds.dataset_hash)
    except ValueError as exc:
        raise FaceprintError(str(exc), code="prediction_error", status_code=400) from exc


@router.get("/history")
def read_history(db: Session = Depends(get_db)) -> dict:
    settings = get_settings()
    ds = extract_dataset(db)
    return {"history": read_experiment_history(settings.data_dir, ds.dataset_hash)}
