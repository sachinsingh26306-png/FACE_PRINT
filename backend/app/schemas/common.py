"""Common API response schemas."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    service: str
    version: str
    phase: int
    environment: str
    database_connected: bool
    models_ready: bool
    storage_outside_cloud_sync: bool = True
    uptime_seconds: float
    timestamp: datetime
    request_id: str
