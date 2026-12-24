"""Read-only biometric dataset extraction, validation, cleaning, and fingerprinting."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.database.models import EnrollmentSession, FaceEmbedding, Participant

QUALITY_NUMERIC_COLS: tuple[str, ...] = (
    "quality_score",
    "detection_score",
    "raw_norm",
    "l2_norm",
    "brightness",
    "contrast",
    "sharpness",
    "blur_score",
    "face_ratio",
    "center_offset_x",
    "center_offset_y",
    "yaw",
    "pitch",
    "roll",
)


@dataclass
class ExtractedDataset:
    """In-memory structured dataset with pseudonymous IDs and strict quality reporting.

    Original biometric records are NEVER modified or deleted. Invalid vectors
    are excluded from `valid_matrix` and accounted for in `excluded_reasons`.
    """

    dataset_hash: str
    total_participants: int
    total_sessions: int
    total_raw_samples: int
    metadata_df: pd.DataFrame  # Only valid rows matching valid_matrix row order
    raw_metadata_df: pd.DataFrame  # All rows including excluded
    valid_matrix: np.ndarray  # Shape (N_valid, 128), float32, L2-normalized
    participant_code_to_name: dict[str, str]
    participant_code_to_id: dict[str, str]
    excluded_count: int = 0
    excluded_reasons: dict[str, int] = field(default_factory=dict)
    duplicate_exact_count: int = 0
    duplicate_near_count: int = 0
    missing_values: dict[str, int] = field(default_factory=dict)
    zero_variance_features: list[str] = field(default_factory=list)

    @property
    def n_valid(self) -> int:
        return int(self.valid_matrix.shape[0])

    @property
    def n_participants_with_valid(self) -> int:
        if self.metadata_df.empty:
            return 0
        return int(self.metadata_df["participant_code"].nunique())

    @property
    def sessions_per_participant(self) -> dict[str, int]:
        if self.metadata_df.empty:
            return {}
        return (
            self.metadata_df.groupby("participant_code")["session_code"]
            .nunique()
            .sort_index()
            .astype(int)
            .to_dict()
        )

    @property
    def min_sessions_per_participant(self) -> int:
        spp = self.sessions_per_participant
        return min(spp.values()) if spp else 0

    def partition_by_session_eligibility(
        self, min_sessions: int = 2
    ) -> tuple[list[str], list[dict]]:
        """Split participants into eligible (>= min_sessions) and excluded with reasons."""
        spp = self.sessions_per_participant
        eligible: list[str] = []
        excluded: list[dict] = []
        for code in sorted(spp.keys()):
            count = spp[code]
            if count >= min_sessions:
                eligible.append(code)
            else:
                excluded.append(
                    {
                        "participant_code": code,
                        "session_count": count,
                        "reason": (
                            f"Has {count} session{'s' if count != 1 else ''}; "
                            f"at least {min_sessions} independent sessions required."
                        ),
                    }
                )
        return eligible, excluded


def _parse_json_safe(raw: str | None) -> dict:
    if not raw:
        return {}
    try:
        data = json.loads(raw)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def extract_dataset(db: Session, expected_dim: int = 128) -> ExtractedDataset:
    """Extract and validate all local SFace embeddings into a clean in-memory dataset."""
    participants = db.scalars(select(Participant).order_by(Participant.created_at.asc(), Participant.id.asc())).all()
    sessions = db.scalars(
        select(EnrollmentSession).order_by(EnrollmentSession.started_at.asc(), EnrollmentSession.id.asc())
    ).all()
    embeddings = db.scalars(
        select(FaceEmbedding).order_by(FaceEmbedding.created_at.asc(), FaceEmbedding.id.asc())
    ).all()

    p_id_to_code: dict[str, str] = {}
    p_code_to_name: dict[str, str] = {}
    p_code_to_id: dict[str, str] = {}
    for idx, p in enumerate(participants, start=1):
        code = f"P{idx:02d}"
        p_id_to_code[p.id] = code
        p_code_to_name[code] = p.display_name
        p_code_to_id[code] = p.id

    s_id_to_code: dict[str, str] = {}
    for idx, s in enumerate(sessions, start=1):
        s_id_to_code[s.id] = f"S{idx:02d}"

    # Build deterministic dataset fingerprint for cache invalidation
    fp = hashlib.sha256()
    fp.update(f"p={len(participants)}|s={len(sessions)}|e={len(embeddings)}".encode("utf-8"))
    for p in participants:
        fp.update(f"|{p.id}:{p.display_name}:{p.updated_at.isoformat()}".encode("utf-8"))
    for e in embeddings:
        fp.update(f"|{e.id}:{e.session_id}:{e.pose_category}".encode("utf-8"))
    dataset_hash = fp.hexdigest()[:20]

    raw_rows: list[dict] = []
    valid_rows: list[dict] = []
    valid_vectors: list[np.ndarray] = []
    excluded_reasons: dict[str, int] = {}
    seen_hashes: set[str] = set()
    duplicate_exact_count = 0

    def _bump(reason: str) -> None:
        excluded_reasons[reason] = excluded_reasons.get(reason, 0) + 1

    for idx, e in enumerate(embeddings, start=1):
        qmeta = _parse_json_safe(e.quality_meta_json)
        p_code = p_id_to_code.get(e.participant_id or "", "UNASSIGNED")
        s_code = s_id_to_code.get(e.session_id or "", "S00")
        row = {
            "sample_id": f"E{idx:04d}",
            "participant_code": p_code,
            "session_code": s_code,
            "pose_category": str(e.pose_category or "unknown"),
            "quality_score": float(e.quality_score) if e.quality_score is not None else np.nan,
            "detection_score": float(e.detection_score) if e.detection_score is not None else np.nan,
            "raw_norm": float(e.raw_norm) if e.raw_norm is not None else np.nan,
            "l2_norm": float(e.l2_norm) if e.l2_norm is not None else np.nan,
            "brightness": float(qmeta["brightness"]) if "brightness" in qmeta else np.nan,
            "contrast": float(qmeta["contrast"]) if "contrast" in qmeta else np.nan,
            "sharpness": float(qmeta["sharpness"]) if "sharpness" in qmeta else np.nan,
            "blur_score": float(qmeta["blur_score"]) if "blur_score" in qmeta else np.nan,
            "face_ratio": float(qmeta["face_ratio"]) if "face_ratio" in qmeta else np.nan,
            "center_offset_x": float(qmeta["center_offset_x"]) if "center_offset_x" in qmeta else np.nan,
            "center_offset_y": float(qmeta["center_offset_y"]) if "center_offset_y" in qmeta else np.nan,
            "yaw": float(qmeta["yaw"]) if "yaw" in qmeta else np.nan,
            "pitch": float(qmeta["pitch"]) if "pitch" in qmeta else np.nan,
            "roll": float(qmeta["roll"]) if "roll" in qmeta else np.nan,
            "captured_at": e.created_at.isoformat() if e.created_at else None,
        }

        is_valid = True
        if e.embedding_blob is None or len(e.embedding_blob) != expected_dim * 4:
            _bump("wrong_dimension")
            is_valid = False
        elif p_code == "UNASSIGNED":
            _bump("unassigned_participant")
            is_valid = False
        else:
            vec = np.frombuffer(e.embedding_blob, dtype=np.float32).copy()
            if not np.all(np.isfinite(vec)):
                _bump("non_finite_values")
                is_valid = False
            else:
                norm = float(np.linalg.norm(vec))
                if norm <= 1e-8 or not np.isfinite(norm):
                    _bump("zero_norm_vector")
                    is_valid = False
                else:
                    vec_norm = (vec / norm).astype(np.float32)
                    vec_hash = hashlib.sha256(vec_norm.tobytes()).hexdigest()
                    if vec_hash in seen_hashes:
                        duplicate_exact_count += 1
                    else:
                        seen_hashes.add(vec_hash)

                    row["is_valid"] = True
                    valid_rows.append(row)
                    valid_vectors.append(vec_norm)

        if not is_valid:
            row["is_valid"] = False
        raw_rows.append(row)

    raw_df = pd.DataFrame(raw_rows)
    valid_df = pd.DataFrame(valid_rows)
    valid_matrix = (
        np.stack(valid_vectors, axis=0).astype(np.float32)
        if valid_vectors
        else np.empty((0, expected_dim), dtype=np.float32)
    )

    # Near-duplicate detection (cosine > 0.9999) capped for large datasets
    duplicate_near_count = 0
    if 2 <= valid_matrix.shape[0] <= 1000:
        sim = valid_matrix @ valid_matrix.T
        upper = np.triu(sim, k=1)
        duplicate_near_count = int(np.sum(upper > 0.9999))

    missing_values: dict[str, int] = {}
    zero_var: list[str] = []
    if not valid_df.empty:
        for col in QUALITY_NUMERIC_COLS:
            if col in valid_df.columns:
                miss = int(valid_df[col].isna().sum())
                if miss > 0:
                    missing_values[col] = miss
                series = valid_df[col].dropna()
                if len(series) >= 2 and float(series.std(ddof=0)) == 0.0:
                    zero_var.append(col)

    return ExtractedDataset(
        dataset_hash=dataset_hash,
        total_participants=len(participants),
        total_sessions=len(sessions),
        total_raw_samples=len(embeddings),
        metadata_df=valid_df,
        raw_metadata_df=raw_df,
        valid_matrix=valid_matrix,
        participant_code_to_name=p_code_to_name,
        participant_code_to_id=p_code_to_id,
        excluded_count=len(embeddings) - len(valid_rows),
        excluded_reasons=excluded_reasons,
        duplicate_exact_count=duplicate_exact_count,
        duplicate_near_count=duplicate_near_count,
        missing_values=missing_values,
        zero_variance_features=zero_var,
    )


def build_synthetic_dataset(
    *,
    n_participants: int = 4,
    sessions_per_participant: int = 3,
    samples_per_pose: int = 4,
    embedding_dim: int = 128,
    seed: int = 42,
) -> ExtractedDataset:
    """Create a clearly separated synthetic fixture for automated tests and notebook demos.

    NEVER called by production API endpoints.
    """
    rng = np.random.default_rng(seed)
    poses = ("front", "left", "right", "up", "down")
    rows: list[dict] = []
    vecs: list[np.ndarray] = []
    p_code_to_name: dict[str, str] = {}
    p_code_to_id: dict[str, str] = {}

    sample_idx = 1
    session_idx = 1
    for p_idx in range(1, n_participants + 1):
        p_code = f"P{p_idx:02d}"
        p_code_to_name[p_code] = f"Synthetic Person {p_idx}"
        p_code_to_id[p_code] = f"syn-p-{p_idx}"
        proto = rng.normal(size=embedding_dim).astype(np.float32)
        proto /= np.linalg.norm(proto)

        for s_num in range(1, sessions_per_participant + 1):
            s_code = f"S{session_idx:02d}"
            session_idx += 1
            session_drift = rng.normal(scale=0.06, size=embedding_dim).astype(np.float32)
            for pose in poses:
                for _ in range(samples_per_pose):
                    noise = rng.normal(scale=0.14, size=embedding_dim).astype(np.float32)
                    v = proto + session_drift + noise
                    raw_norm = float(np.linalg.norm(v))
                    v_norm = (v / raw_norm).astype(np.float32)
                    yaw = {"front": 0.0, "left": -22.0, "right": 22.0, "up": 0.0, "down": 0.0}[pose] + float(rng.normal(0, 3))
                    pitch = {"front": 0.0, "left": 0.0, "right": 0.0, "up": -14.0, "down": 14.0}[pose] + float(rng.normal(0, 2.5))
                    brightness = float(np.clip(rng.normal(132, 18), 60, 210))
                    contrast = float(np.clip(rng.normal(46, 8), 26, 80))
                    sharpness = float(np.clip(rng.normal(115, 28), 45, 240))
                    quality = float(np.clip(0.55 + 0.002 * sharpness + rng.normal(0, 0.05), 0.50, 0.98))
                    rows.append(
                        {
                            "sample_id": f"E{sample_idx:04d}",
                            "participant_code": p_code,
                            "session_code": s_code,
                            "pose_category": pose,
                            "quality_score": quality,
                            "detection_score": float(np.clip(rng.normal(0.92, 0.03), 0.70, 0.99)),
                            "raw_norm": raw_norm,
                            "l2_norm": 1.0,
                            "brightness": brightness,
                            "contrast": contrast,
                            "sharpness": sharpness,
                            "blur_score": float(np.clip(sharpness / 180.0, 0.0, 1.0)),
                            "face_ratio": float(np.clip(rng.normal(0.45, 0.05), 0.25, 0.70)),
                            "center_offset_x": float(rng.normal(0, 0.05)),
                            "center_offset_y": float(rng.normal(0, 0.05)),
                            "yaw": yaw,
                            "pitch": pitch,
                            "roll": float(rng.normal(0, 3.0)),
                            "captured_at": f"2026-01-{s_num:02d}T12:00:00+00:00",
                            "is_valid": True,
                        }
                    )
                    vecs.append(v_norm)
                    sample_idx += 1

    df = pd.DataFrame(rows)
    matrix = np.stack(vecs, axis=0).astype(np.float32)
    return ExtractedDataset(
        dataset_hash=f"synthetic-{n_participants}-{sessions_per_participant}-{seed}",
        total_participants=n_participants,
        total_sessions=n_participants * sessions_per_participant,
        total_raw_samples=len(rows),
        metadata_df=df,
        raw_metadata_df=df.copy(),
        valid_matrix=matrix,
        participant_code_to_name=p_code_to_name,
        participant_code_to_id=p_code_to_id,
    )
