"""Schemas for evidence items and paginated evidence responses."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field

from app.schemas.detection import DetectionResponse


class EvidenceItemResponse(BaseModel):
    """Serialized forensic evidence artifact along with its associated detections."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    case_id: int
    source_path: str
    archive_member: str | None = None
    media_type: str
    detected_mime: str
    file_extension: str
    extension_mismatch: bool
    sha256: str
    dhash: str | None = None
    cluster_id: str | None = None
    cluster_size: int = 1
    cluster_flagged_count: int = 0
    file_size_bytes: int
    image_width: int | None = None
    image_height: int | None = None
    has_alpha: bool = False
    frame_timestamp_ms: int | None = None
    exif_json: str | None = None
    scanned_at: datetime
    detections: list[DetectionResponse] = Field(default_factory=list)


class PaginatedEvidenceResponse(BaseModel):
    """Paginated evidence query result."""

    total: int
    page: int
    page_size: int
    items: list[EvidenceItemResponse]
    available_stage1_classes: list[str] = Field(default_factory=list)


class CrossCaseMatchItem(BaseModel):
    """Evidence artifact found in another (or searched) case matching SHA-256 or dHash."""

    case_id: int
    case_name: str
    case_status: str
    evidence_item_id: int
    source_path: str
    archive_member: str | None = None
    media_type: str
    sha256: str
    dhash: str | None = None
    match_type: str
    hamming_distance: int | None = None
    extension_mismatch: bool = False
    detections_count: int = 0
    top_class: str | None = None
    top_conf: float | None = None


class CrossCaseMatchesResponse(BaseModel):
    """Cross-case hash and perceptual similarity matches for a single evidence item."""

    item_id: int
    case_id: int
    sha256: str
    dhash: str | None = None
    total_matches: int
    matches: list[CrossCaseMatchItem]
