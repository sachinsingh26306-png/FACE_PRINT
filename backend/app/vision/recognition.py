"""Facial recognition matching engine with ambiguity rejection and temporal smoothing.

Provisional academic thresholds — cosine similarity is NOT a probability or accuracy %.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from app.vision.config import DEFAULT_VISION_CONFIG, RecognitionThresholds
from app.vision.embedder import InvalidEmbeddingError, cosine_similarity


@dataclass(frozen=True)
class EnrolledProfile:
    participant_id: str
    display_name: str
    representative: np.ndarray
    sample_count: int


@dataclass(frozen=True)
class MatchResult:
    status: str  # "matched" | "unknown" | "ambiguous" | "empty_database"
    participant_id: str | None
    display_name: str | None
    similarity: float | None
    second_best_similarity: float | None
    threshold_used: float
    reason: str

    def to_public_dict(self) -> dict:
        return {
            "status": self.status,
            "participant_id": self.participant_id,
            "display_name": self.display_name,
            "similarity": round(self.similarity, 4) if self.similarity is not None else None,
            "second_best_similarity": (
                round(self.second_best_similarity, 4) if self.second_best_similarity is not None else None
            ),
            "threshold_used": self.threshold_used,
            "reason": self.reason,
            "threshold_is_provisional": True,
        }


def match_embedding(
    query: np.ndarray,
    profiles: list[EnrolledProfile],
    thresholds: RecognitionThresholds = DEFAULT_VISION_CONFIG.recognition,
) -> MatchResult:
    """Compare one validated query embedding against enrolled profiles.

    Never forces the closest participant when similarity is below threshold or
    when the margin to the runner-up is ambiguous.
    """
    if not profiles:
        return MatchResult(
            status="empty_database",
            participant_id=None,
            display_name=None,
            similarity=None,
            second_best_similarity=None,
            threshold_used=thresholds.match_threshold,
            reason="No enrolled participants in local database.",
        )

    scored: list[tuple[float, EnrolledProfile]] = []
    for profile in profiles:
        try:
            sim = cosine_similarity(query, profile.representative, expected_dim=thresholds.embedding_dim)
            scored.append((sim, profile))
        except InvalidEmbeddingError:
            continue

    if not scored:
        return MatchResult(
            status="empty_database",
            participant_id=None,
            display_name=None,
            similarity=None,
            second_best_similarity=None,
            threshold_used=thresholds.match_threshold,
            reason="No valid enrolled embeddings available.",
        )

    scored.sort(key=lambda item: item[0], reverse=True)
    best_sim, best_profile = scored[0]
    second_sim = scored[1][0] if len(scored) > 1 else None

    if best_sim < thresholds.match_threshold:
        return MatchResult(
            status="unknown",
            participant_id=None,
            display_name=None,
            similarity=best_sim,
            second_best_similarity=second_sim,
            threshold_used=thresholds.match_threshold,
            reason="Similarity below provisional recognition threshold.",
        )

    if second_sim is not None and (best_sim - second_sim) < thresholds.ambiguous_margin:
        return MatchResult(
            status="ambiguous",
            participant_id=None,
            display_name=None,
            similarity=best_sim,
            second_best_similarity=second_sim,
            threshold_used=thresholds.match_threshold,
            reason="Top two candidates are too close to distinguish reliably.",
        )

    return MatchResult(
        status="matched",
        participant_id=best_profile.participant_id,
        display_name=best_profile.display_name,
        similarity=best_sim,
        second_best_similarity=second_sim,
        threshold_used=thresholds.match_threshold,
        reason="Matched above provisional cosine threshold.",
    )


class MatchStabilizer:
    """Stabilizes live recognition results across consecutive frames."""

    def __init__(
        self,
        window_size: int = DEFAULT_VISION_CONFIG.recognition.stabilize_window,
        required_hits: int = DEFAULT_VISION_CONFIG.recognition.stabilize_required,
    ) -> None:
        self._window: deque[MatchResult] = deque(maxlen=window_size)
        self._required = required_hits

    def reset(self) -> None:
        self._window.clear()

    def push(self, result: MatchResult) -> MatchResult:
        self._window.append(result)
        if result.status == "matched" and result.participant_id is not None:
            hits = sum(1 for item in self._window if item.participant_id == result.participant_id)
            if hits < self._required:
                return MatchResult(
                    status="stabilizing",
                    participant_id=None,
                    display_name=None,
                    similarity=result.similarity,
                    second_best_similarity=result.second_best_similarity,
                    threshold_used=result.threshold_used,
                    reason="Confirming match across consecutive frames...",
                )
        return result
