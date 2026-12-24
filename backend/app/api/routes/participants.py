"""Participant profile and multi-session management endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.database.session import get_db
from app.services.participant_service import (
    delete_participant,
    get_participant_detail,
    list_participant_sessions,
    list_participants,
    rename_participant,
)

router = APIRouter(prefix="/participants", tags=["participants"])


class RenameParticipantRequest(BaseModel):
    display_name: str = Field(min_length=1, max_length=120)


@router.get("")
def read_participants(db: Session = Depends(get_db)) -> dict:
    items = list_participants(db)
    return {"participants": items, "count": len(items)}


@router.get("/{participant_id}")
def read_participant(participant_id: str, db: Session = Depends(get_db)) -> dict:
    return get_participant_detail(db, participant_id)


@router.patch("/{participant_id}")
def update_participant_name(
    participant_id: str,
    payload: RenameParticipantRequest,
    db: Session = Depends(get_db),
) -> dict:
    return rename_participant(db, participant_id, payload.display_name)


@router.delete("/{participant_id}")
def remove_participant(participant_id: str, db: Session = Depends(get_db)) -> dict:
    return delete_participant(db, participant_id)


@router.get("/{participant_id}/sessions")
def read_participant_sessions(participant_id: str, db: Session = Depends(get_db)) -> dict:
    items = list_participant_sessions(db, participant_id)
    return {"sessions": items, "count": len(items)}
