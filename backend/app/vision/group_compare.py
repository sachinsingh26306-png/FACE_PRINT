"""Group photo multi-face detection and reference matching engine.

Strictly local, in-memory processing with no raw photo persistence.
Matching thresholds are provisional academic defaults — cosine similarity is a
geometric vector metric and NOT a probability or verified accuracy percentage.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import cv2
import numpy as np

from app.vision.config import DEFAULT_VISION_CONFIG, RecognitionThresholds
from app.vision.detector import DetectedFace
from app.vision.embedder import InvalidEmbeddingError, cosine_similarity, euclidean_distance
from app.vision.pipeline import VisionPipeline


@dataclass(frozen=True)
class GroupMatchThresholds:
    reliable_match: float = 0.40
    uncertain_low: float = 0.30
    ambiguous_margin: float = 0.06
    min_sharpness_warning: float = 38.0
    min_face_height_px_warning: int = 44


DEFAULT_GROUP_THRESHOLDS = GroupMatchThresholds()


def _compute_crop_quality(frame_bgr: np.ndarray, face: DetectedFace, cfg: GroupMatchThresholds) -> tuple[float, float, str | None]:
    """Compute lightweight brightness/sharpness indicators for a detected face crop."""
    h, w = frame_bgr.shape[:2]
    x1 = max(0, int(round(face.x)))
    y1 = max(0, int(round(face.y)))
    x2 = min(w, int(round(face.x + face.width)))
    y2 = min(h, int(round(face.y + face.height)))
    if x2 <= x1 + 4 or y2 <= y1 + 4:
        return 0.0, 0.0, "very_small"

    roi = frame_bgr[y1:y2, x1:x2]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    brightness = float(np.mean(gray))
    resized = cv2.resize(gray, (96, 96), interpolation=cv2.INTER_AREA)
    sharpness = float(cv2.Laplacian(resized, cv2.CV_64F).var())

    flag: str | None = None
    if face.height < cfg.min_face_height_px_warning:
        flag = "small_face"
    elif sharpness < cfg.min_sharpness_warning:
        flag = "blurry"
    elif brightness < 45.0:
        flag = "dark"
    elif brightness > 225.0:
        flag = "overexposed"

    return round(brightness, 1), round(sharpness, 1), flag


def evaluate_group_candidates(
    candidates: list[dict],
    thresholds: GroupMatchThresholds = DEFAULT_GROUP_THRESHOLDS,
) -> tuple[str, str, int | None, list[int]]:
    """Assign match status to ranked candidate faces without forcing weak or ambiguous matches.

    Expects `candidates` sorted descending by `cosine_similarity`.
    Returns: (overall_status, overall_label, matched_face_number, uncertain_face_numbers)
    """
    if not candidates:
        return "no_faces", "No faces detected in this photo", None, []

    best = candidates[0]["cosine_similarity"]
    second = candidates[1]["cosine_similarity"] if len(candidates) > 1 else None

    uncertain_nums: list[int] = []

    if best >= thresholds.reliable_match:
        if second is not None and (best - second) < thresholds.ambiguous_margin:
            # Ambiguous: multiple faces score similarly — do NOT arbitrarily choose one
            for cand in candidates:
                if cand["cosine_similarity"] >= max(thresholds.uncertain_low, best - thresholds.ambiguous_margin):
                    cand["status"] = "uncertain"
                    uncertain_nums.append(cand["face_number"])
                else:
                    cand["status"] = "other"
            return (
                "ambiguous",
                "Multiple similar candidates — uncertain match",
                None,
                uncertain_nums,
            )

        candidates[0]["status"] = "matched"
        for cand in candidates[1:]:
            if cand["cosine_similarity"] >= thresholds.uncertain_low and (best - cand["cosine_similarity"]) < thresholds.ambiguous_margin * 1.5:
                cand["status"] = "uncertain"
                uncertain_nums.append(cand["face_number"])
            else:
                cand["status"] = "other"
        return (
            "matched",
            f"Reliable match found (Face {candidates[0]['face_number']})",
            candidates[0]["face_number"],
            uncertain_nums,
        )

    if best >= thresholds.uncertain_low:
        for cand in candidates:
            if cand["cosine_similarity"] >= thresholds.uncertain_low:
                cand["status"] = "uncertain"
                uncertain_nums.append(cand["face_number"])
            else:
                cand["status"] = "other"
        return (
            "uncertain",
            "Possible match below reliable threshold",
            None,
            uncertain_nums,
        )

    for cand in candidates:
        cand["status"] = "other"
    return (
        "not_found",
        "Reference person not found in this photo",
        None,
        [],
    )


def match_reference_in_group_frame(
    pipeline: VisionPipeline,
    reference_vec: np.ndarray,
    group_frame_bgr: np.ndarray,
    *,
    rec_cfg: RecognitionThresholds = DEFAULT_VISION_CONFIG.recognition,
    thresholds: GroupMatchThresholds = DEFAULT_GROUP_THRESHOLDS,
) -> dict:
    """Detect all faces in a group photo and rank cosine similarity against a reference vector."""
    t0 = time.perf_counter()
    frame_h, frame_w = group_frame_bgr.shape[:2]

    detected_faces = pipeline.detector.detect(group_frame_bgr)
    if not detected_faces:
        return {
            "frame_size": [int(frame_w), int(frame_h)],
            "face_count": 0,
            "scored_face_count": 0,
            "skipped_face_count": 0,
            "overall_status": "no_faces",
            "overall_label": "No faces detected in this photo",
            "explanation": "Try a clearer, well-lit group photo with visible faces.",
            "best_similarity": None,
            "second_best_similarity": None,
            "matched_face_number": None,
            "uncertain_face_numbers": [],
            "faces": [],
            "quality_warnings": [],
            "thresholds": {
                "reliable_match": thresholds.reliable_match,
                "uncertain_low": thresholds.uncertain_low,
                "ambiguous_margin": thresholds.ambiguous_margin,
                "provisional": True,
            },
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
            "model_version": f"{rec_cfg.model_name}-{rec_cfg.model_version}",
            "note": (
                "Cosine similarity is a geometric vector metric, not a probability. "
                "Unrelated people in the photo are never identified."
            ),
        }

    raw_candidates: list[dict] = []
    skipped_count = 0
    warnings_set: set[str] = set()

    for face in detected_faces:
        try:
            emb = pipeline.embedder.extract(group_frame_bgr, face)
            cos_sim = cosine_similarity(reference_vec, emb.vector, expected_dim=rec_cfg.embedding_dim)
            l2_dist = euclidean_distance(reference_vec, emb.vector, expected_dim=rec_cfg.embedding_dim)
            brightness, sharpness, q_flag = _compute_crop_quality(group_frame_bgr, face, thresholds)
        except (InvalidEmbeddingError, ValueError, cv2.error):
            skipped_count += 1
            continue

        if q_flag:
            warnings_set.add(q_flag)

        norm_x = max(0.0, min(1.0, float(face.nx)))
        norm_y = max(0.0, min(1.0, float(face.ny)))
        norm_w = max(0.0, min(1.0 - norm_x, float(face.nw)))
        norm_h = max(0.0, min(1.0 - norm_y, float(face.nh)))

        raw_candidates.append(
            {
                "bbox": {
                    "x": round(float(face.x), 1),
                    "y": round(float(face.y), 1),
                    "width": round(float(face.width), 1),
                    "height": round(float(face.height), 1),
                },
                "normalized_bbox": {
                    "x": round(norm_x, 5),
                    "y": round(norm_y, 5),
                    "width": round(norm_w, 5),
                    "height": round(norm_h, 5),
                },
                "detection_score": round(float(face.confidence), 3),
                "cosine_similarity": round(float(cos_sim), 4),
                "euclidean_distance": round(float(l2_dist), 4),
                "brightness": brightness,
                "sharpness": sharpness,
                "quality_flag": q_flag,
                "status": "other",
            }
        )

    # Sort descending by cosine similarity and assign anonymous 1-indexed face numbers
    raw_candidates.sort(key=lambda item: item["cosine_similarity"], reverse=True)
    for idx, cand in enumerate(raw_candidates, start=1):
        cand["face_number"] = idx

    overall_status, overall_label, matched_num, uncertain_nums = evaluate_group_candidates(
        raw_candidates, thresholds=thresholds
    )

    best_sim = raw_candidates[0]["cosine_similarity"] if raw_candidates else None
    second_sim = raw_candidates[1]["cosine_similarity"] if len(raw_candidates) > 1 else None

    explanation_map = {
        "matched": (
            f"Face {matched_num} exceeded the provisional match threshold ({thresholds.reliable_match:.2f}) "
            f"with sufficient margin over other faces."
        ),
        "ambiguous": (
            f"Multiple faces scored within {thresholds.ambiguous_margin:.2f} of the top score. "
            "No single match was forced."
        ),
        "uncertain": (
            f"The highest score ({best_sim:.3f}) fell inside the uncertain band "
            f"({thresholds.uncertain_low:.2f}–{thresholds.reliable_match:.2f})."
            if best_sim is not None
            else "Result is inconclusive."
        ),
        "not_found": (
            f"No detected face reached the uncertain band ({thresholds.uncertain_low:.2f}). "
            "The reference person appears absent or heavily obscured."
        ),
        "no_faces": "No faces could be extracted from this photograph.",
    }

    return {
        "frame_size": [int(frame_w), int(frame_h)],
        "face_count": len(detected_faces),
        "scored_face_count": len(raw_candidates),
        "skipped_face_count": skipped_count,
        "overall_status": overall_status,
        "overall_label": overall_label,
        "explanation": explanation_map.get(overall_status, ""),
        "best_similarity": best_sim,
        "second_best_similarity": second_sim,
        "matched_face_number": matched_num,
        "uncertain_face_numbers": uncertain_nums,
        "faces": raw_candidates,
        "quality_warnings": sorted(warnings_set),
        "thresholds": {
            "reliable_match": thresholds.reliable_match,
            "uncertain_low": thresholds.uncertain_low,
            "ambiguous_margin": thresholds.ambiguous_margin,
            "provisional": True,
        },
        "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
        "model_version": f"{rec_cfg.model_name}-{rec_cfg.model_version}",
        "note": (
            "Cosine similarity is a geometric vector metric, not a probability or accuracy percentage. "
            "Unrelated people in the photo are never identified. Thresholds are provisional academic defaults."
        ),
    }
