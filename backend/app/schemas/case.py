"""Schemas for forensic case lifecycle and audit logs."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

CaseStatus = Literal["created", "running", "paused", "completed", "failed"]


class CaseCreate(BaseModel):
    """Payload for creating a new forensic visual triage case."""

    name: str = Field(..., min_length=1, max_length=255)
    investigator: str = Field(..., min_length=1, max_length=255)
    target_path: str = Field(..., min_length=1)
    model_path: str | None = Field(
        default=None,
        description="Optional path to Stage 1 ONNX model; defaults to models/stage1/best.onnx.",
    )
    provider: str = Field(default="CPUExecutionProvider", max_length=64)
    confidence_threshold: float = Field(default=0.35, ge=0.01, le=0.99)
    min_scan_dimension: int | None = Field(
        default=None,
        ge=0,
        le=4096,
        description=(
            "Optional minimum pixel dimension (min(width, height)) required to run inference; "
            "0 scans all images including tiny icons."
        ),
    )


class CaseUpdate(BaseModel):
    """Payload for updating mutable case metadata (name / investigator)."""

    name: str | None = Field(default=None, min_length=1, max_length=255)
    investigator: str | None = Field(default=None, min_length=1, max_length=255)


class CaseDeleteResponse(BaseModel):
    """Confirmation payload returned when a case is cascade-deleted."""

    deleted: bool = True
    case_id: int


class ScanStartRequest(BaseModel):
    """Optional overrides when starting or resuming a scan."""

    video_sample_fps: float | None = Field(
        default=None,
        gt=0.0,
        le=30.0,
        description="Frames per second sampled from video files (default: 1.0 FPS).",
    )


class CaseResponse(BaseModel):
    """Serialized forensic case metadata and scan progress summary."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    name: str
    investigator: str
    target_path: str
    model_path: str
    model_sha256: str
    stage2_active: bool = False
    stage2_model_sha256: str | None = None
    provider: str
    confidence_threshold: float
    min_scan_dimension: int = 0
    status: str
    total_files_scanned: int
    total_flagged: int
    created_at: datetime
    completed_at: datetime | None = None


class AuditLogResponse(BaseModel):
    """Serialized chain-of-custody audit log entry."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    case_id: int
    event_type: str
    details_json: str
    created_at: datetime
