"""SQLAlchemy ORM models for forensic cases, evidence items, detections, and audit logs."""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.database import Base


def utcnow() -> datetime:
    """Return timezone-aware UTC timestamp."""
    return datetime.now(timezone.utc)


class Case(Base):
    """Forensic triage case tracking scan configuration, model integrity, and progress."""

    __tablename__ = "cases"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    investigator: Mapped[str] = mapped_column(String(255), nullable=False)
    target_path: Mapped[str] = mapped_column(Text, nullable=False)
    model_path: Mapped[str] = mapped_column(Text, nullable=False)
    model_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    stage2_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    stage2_model_sha256: Mapped[str | None] = mapped_column(String(64), nullable=True)
    provider: Mapped[str] = mapped_column(
        String(64), nullable=False, default="CPUExecutionProvider"
    )
    confidence_threshold: Mapped[float] = mapped_column(Float, nullable=False, default=0.35)
    min_scan_dimension: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="created", index=True)
    total_files_scanned: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    total_flagged: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    evidence_items: Mapped[list[EvidenceItem]] = relationship(
        back_populates="case", cascade="all, delete-orphan"
    )
    detections: Mapped[list[Detection]] = relationship(
        back_populates="case", cascade="all, delete-orphan"
    )
    audit_logs: Mapped[list[AuditLog]] = relationship(
        back_populates="case", cascade="all, delete-orphan"
    )


class EvidenceItem(Base):
    """Single scanned forensic artifact: image, in-memory ZIP member, or video frame."""

    __tablename__ = "evidence_items"
    __table_args__ = (
        Index(
            "ix_evidence_resume_key",
            "case_id",
            "source_path",
            "archive_member",
            "sha256",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    case_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("cases.id", ondelete="CASCADE"), nullable=False, index=True
    )
    source_path: Mapped[str] = mapped_column(Text, nullable=False)
    archive_member: Mapped[str | None] = mapped_column(Text, nullable=True)
    media_type: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    detected_mime: Mapped[str] = mapped_column(String(128), nullable=False)
    file_extension: Mapped[str] = mapped_column(String(32), nullable=False, default="")
    extension_mismatch: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, index=True
    )
    sha256: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    dhash: Mapped[str | None] = mapped_column(String(16), nullable=True, index=True)
    cluster_id: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    file_size_bytes: Mapped[int] = mapped_column(Integer, nullable=False)
    image_width: Mapped[int | None] = mapped_column(Integer, nullable=True)
    image_height: Mapped[int | None] = mapped_column(Integer, nullable=True)
    has_alpha: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    frame_timestamp_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
    exif_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    scanned_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )

    case: Mapped[Case] = relationship(back_populates="evidence_items")
    detections: Mapped[list[Detection]] = relationship(
        back_populates="evidence_item", cascade="all, delete-orphan"
    )


class Detection(Base):
    """Stage 1 (and optional Stage 2) weapon detection bound to an EvidenceItem."""

    __tablename__ = "detections"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    evidence_item_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("evidence_items.id", ondelete="CASCADE"), nullable=False, index=True
    )
    case_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("cases.id", ondelete="CASCADE"), nullable=False, index=True
    )
    stage1_class: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    stage1_conf: Mapped[float] = mapped_column(Float, nullable=False, index=True)
    bbox_x1: Mapped[float] = mapped_column(Float, nullable=False)
    bbox_y1: Mapped[float] = mapped_column(Float, nullable=False)
    bbox_x2: Mapped[float] = mapped_column(Float, nullable=False)
    bbox_y2: Mapped[float] = mapped_column(Float, nullable=False)
    stage2_subtype: Mapped[str | None] = mapped_column(String(128), nullable=True)
    stage2_conf: Mapped[float | None] = mapped_column(Float, nullable=True)
    inference_ms: Mapped[float] = mapped_column(Float, nullable=False)
    review_status: Mapped[str] = mapped_column(
        String(32), nullable=False, default="pending", index=True
    )
    analyst_notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    reviewed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    evidence_item: Mapped[EvidenceItem] = relationship(back_populates="detections")
    case: Mapped[Case] = relationship(back_populates="detections")


class AuditLog(Base):
    """Immutable chain-of-custody audit log recording case, scan, and review events."""

    __tablename__ = "audit_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    case_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("cases.id", ondelete="CASCADE"), nullable=False, index=True
    )
    event_type: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    details_json: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )

    case: Mapped[Case] = relationship(back_populates="audit_logs")
