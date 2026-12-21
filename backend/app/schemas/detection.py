"""Schemas for Stage 1 / Stage 2 detections and human analyst review updates."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

ReviewStatus = Literal["pending", "confirmed", "false_alarm"]


class DetectionResponse(BaseModel):
    """Serialized weapon detection record."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    evidence_item_id: int
    case_id: int
    stage1_class: str
    stage1_conf: float
    bbox_x1: float
    bbox_y1: float
    bbox_x2: float
    bbox_y2: float
    stage2_subtype: str | None = None
    stage2_conf: float | None = None
    inference_ms: float
    review_status: str
    analyst_notes: str | None = None
    reviewed_at: datetime | None = None


class DetectionReviewUpdate(BaseModel):
    """Request payload for recording an analyst's review verdict."""

    review_status: ReviewStatus
    analyst_notes: str | None = Field(default=None, max_length=4000)


class ClusterReviewResponse(BaseModel):
    """Result of an atomic bulk review update across all detections in a visual cluster."""

    case_id: int
    cluster_id: str
    review_status: ReviewStatus
    analyst_notes: str | None = None
    updated_count: int
    affected_detection_ids: list[int]
    affected_evidence_item_ids: list[int]
    detections: list[DetectionResponse]
