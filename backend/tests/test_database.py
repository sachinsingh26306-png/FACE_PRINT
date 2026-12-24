"""Database initialization and cascading biometric deletion tests."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sqlalchemy.orm import Session

from app.database.init_db import SCHEMA_VERSION, init_database
from app.database.models import AppMetadata, FaceEmbedding, FaceImage, Participant
from app.database.session import create_sqlite_engine


def test_init_database_is_idempotent(tmp_path: Path) -> None:
    db_file = tmp_path / "test_faceprint.db"
    engine = create_sqlite_engine(db_file)
    try:
        init_database(engine)
        init_database(engine)
        with Session(engine) as session:
            meta = session.get(AppMetadata, "schema_version")
            assert meta is not None
            assert meta.value == SCHEMA_VERSION
    finally:
        engine.dispose()


def test_participant_deletion_cascades_biometric_data(tmp_path: Path) -> None:
    db_file = tmp_path / "cascade_test.db"
    engine = create_sqlite_engine(db_file)
    try:
        init_database(engine)
        vector = np.zeros(128, dtype=np.float32).tobytes()

        with Session(engine) as session:
            participant = Participant(
                display_name="Test Subject",
                external_label="TEST-001",
                consent_given=True,
                consent_recorded_at=datetime.now(timezone.utc),
            )
            session.add(participant)
            session.flush()

            image = FaceImage(
                participant_id=participant.id,
                file_path="data/uploads/test.png",
                original_filename="test.png",
                sha256_hash="0" * 64,
                width=320,
                height=320,
                source_type="upload",
            )
            session.add(image)
            session.flush()

            embedding = FaceEmbedding(
                face_image_id=image.id,
                participant_id=participant.id,
                model_name="sface",
                model_version="2021dec",
                embedding_dim=128,
                embedding_blob=vector,
                l2_norm=0.0,
                detection_score=0.99,
            )
            session.add(embedding)
            session.commit()
            pid = participant.id

        with Session(engine) as session:
            target = session.get(Participant, pid)
            assert target is not None
            session.delete(target)
            session.commit()

        with Session(engine) as session:
            assert session.query(Participant).count() == 0
            assert session.query(FaceImage).count() == 0
            assert session.query(FaceEmbedding).count() == 0
    finally:
        engine.dispose()
