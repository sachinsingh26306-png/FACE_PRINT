"""Aggregated API router mounted under /api."""

from fastapi import APIRouter

from app.api.routes import analytics, compare, database, enrollment, feature_lab, health, model_lab, models, participants, research_lab, system, ws

api_router = APIRouter(prefix="/api")
api_router.include_router(health.router)
api_router.include_router(system.router)
api_router.include_router(models.router)
api_router.include_router(database.router)
api_router.include_router(participants.router)
api_router.include_router(enrollment.router)
api_router.include_router(compare.router)
api_router.include_router(analytics.router)
api_router.include_router(research_lab.router)
api_router.include_router(feature_lab.router)
api_router.include_router(model_lab.router)
api_router.include_router(ws.router)
