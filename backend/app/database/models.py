"""Phase 2 database models for consented enrollment, sessions, and embeddings.

All biometric vectors are stored strictly locally in SQLite outside OneDrive
(%LOCALAPPDATA%\\FACEPRINT\\faceprint.db by default). Deleting a participant
cascades to all associated sessions, image metadata, and embeddings.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone

from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Integer, LargeBinary, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database.base import Base


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _uuid_str() -> str:
    return str(uuid.uuid4())


class AppMetadata(Base):
    """Stores database schema version and initialization metadata."""

    __tablename__ = "app_metadata"

    key: Mapped[str] = mapped_column(String(64), primary_key=True)
    value: Mapped[str] = mapped_column(Text, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now, onupdate=_utc_now)


class Participant(Base):
    """Consented participant profile with cached normalized representative embedding."""

    __tablename__ = "participants"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid_str)
    display_name: Mapped[str] = mapped_column(String(120), nullable=False)
    external_label: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    consent_given: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    consent_recorded_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    consent_notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    representative_embedding_blob: Mapped[bytes | None] = mapped_column(LargeBinary, nullable=True)
    representative_model_version: Mapped[str | None] = mapped_column(String(64), nullable=True)
    sample_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utc_now, onupdate=_utc_now, nullable=False
    )

    sessions: Mapped[list["EnrollmentSession"]] = relationship(
        back_populates="participant",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    face_images: Mapped[list["FaceImage"]] = relationship(
        back_populates="participant",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    face_embeddings: Mapped[list["FaceEmbedding"]] = relationship(
        back_populates="participant",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )


class EnrollmentSession(Base):
    """Tracks an individual guided enrollment capture session for a participant."""

    __tablename__ = "enrollment_sessions"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid_str)
    participant_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("participants.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="completed")
    pose_targets_json: Mapped[str] = mapped_column(Text, nullable=False)
    pose_counts_json: Mapped[str] = mapped_column(Text, nullable=False)
    accepted_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    rejected_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    calibration_pose_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    landmark_backend: Mapped[str] = mapped_column(String(32), nullable=False, default="mediapipe")
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now, nullable=False)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    participant: Mapped[Participant] = relationship(back_populates="sessions")
    embeddings: Mapped[list["FaceEmbedding"]] = relationship(
        back_populates="session",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )


class FaceImage(Base):
    """Optional local image metadata (raw images are NOT saved permanently in Phase 2)."""

    __tablename__ = "face_images"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid_str)
    participant_id: Mapped[str | None] = mapped_column(
        String(36),
        ForeignKey("participants.id", ondelete="CASCADE"),
        nullable=True,
        index=True,
    )
    file_path: Mapped[str] = mapped_column(String(512), nullable=False)
    original_filename: Mapped[str] = mapped_column(String(255), nullable=False)
    sha256_hash: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    width: Mapped[int | None] = mapped_column(Integer, nullable=True)
    height: Mapped[int | None] = mapped_column(Integer, nullable=True)
    source_type: Mapped[str] = mapped_column(String(32), nullable=False, default="webcam")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now, nullable=False)

    participant: Mapped[Participant | None] = relationship(back_populates="face_images")
    embeddings: Mapped[list["FaceEmbedding"]] = relationship(
        back_populates="face_image",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )


class FaceEmbedding(Base):
    """Normalized facial feature vector extracted locally (SFace 128-D float32)."""

    __tablename__ = "face_embeddings"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid_str)
    face_image_id: Mapped[str | None] = mapped_column(
        String(36),
        ForeignKey("face_images.id", ondelete="CASCADE"),
        nullable=True,
        index=True,
    )
    session_id: Mapped[str | None] = mapped_column(
        String(36),
        ForeignKey("enrollment_sessions.id", ondelete="CASCADE"),
        nullable=True,
        index=True,
    )
    participant_id: Mapped[str | None] = mapped_column(
        String(36),
        ForeignKey("participants.id", ondelete="CASCADE"),
        nullable=True,
        index=True,
    )
    model_name: Mapped[str] = mapped_column(String(64), nullable=False, default="sface")
    model_version: Mapped[str] = mapped_column(String(64), nullable=False)
    embedding_dim: Mapped[int] = mapped_column(Integer, nullable=False)
    embedding_blob: Mapped[bytes] = mapped_column(LargeBinary, nullable=False)
    raw_norm: Mapped[float | None] = mapped_column(Float, nullable=True)
    l2_norm: Mapped[float | None] = mapped_column(Float, nullable=True)
    pose_category: Mapped[str] = mapped_column(String(16), nullable=False, default="front", index=True)
    quality_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    quality_meta_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    detection_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    bbox_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    landmarks_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now, nullable=False)

    face_image: Mapped[FaceImage | None] = relationship(back_populates="embeddings")
    session: Mapped[EnrollmentSession | None] = relationship(back_populates="embeddings")
    participant: Mapped[Participant | None] = relationship(back_populates="face_embeddings")
