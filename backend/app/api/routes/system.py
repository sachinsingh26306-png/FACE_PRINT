"""System diagnostics endpoint."""

from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.database.session import get_db
from app.schemas.system import SystemInfoResponse
from app.services.system_service import get_system_info

router = APIRouter(tags=["system"])


@router.get("/system", response_model=SystemInfoResponse)
def read_system_info(db: Session = Depends(get_db)) -> SystemInfoResponse:
    return get_system_info(db)
