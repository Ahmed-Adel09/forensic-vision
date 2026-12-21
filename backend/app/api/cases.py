"""Case lifecycle and scan control endpoints."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi import APIRouter, Body, Depends, HTTPException, Query, Request, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import REPO_ROOT, Settings
from app.db.database import get_db
from app.db.models import AuditLog, Case, utcnow
from app.engine.hashing import sha256_model
from app.engine.pipeline import ScanManager
from app.schemas.case import (
    AuditLogResponse,
    CaseCreate,
    CaseDeleteResponse,
    CaseResponse,
    CaseUpdate,
    ScanStartRequest,
)

router = APIRouter(prefix="/api/cases", tags=["cases"])


def _get_scan_manager(request: Request) -> ScanManager:
    return request.app.state.scan_manager


def _get_settings(request: Request) -> Settings:
    return request.app.state.settings


@router.post("", response_model=CaseResponse, status_code=status.HTTP_201_CREATED)
def create_case(
    payload: CaseCreate,
    request: Request,
    db: Session = Depends(get_db),
) -> Case:
    """Create a new forensic visual triage case and record model chain-of-custody SHA-256."""
    settings = _get_settings(request)

    raw_target = Path(payload.target_path).expanduser()
    target_dir = raw_target.resolve()
    if not target_dir.is_dir() and not raw_target.is_absolute():
        repo_relative = (REPO_ROOT / raw_target).resolve()
        if repo_relative.is_dir():
            target_dir = repo_relative
    if not target_dir.is_dir():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Target evidence path is not an existing directory: {payload.target_path}",
        )

    model_file = (
        Path(payload.model_path).expanduser().resolve()
        if payload.model_path
        else settings.default_model_path.resolve()
    )
    if not model_file.is_file():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Stage 1 ONNX model file not found: {model_file}",
        )

    model_digest = sha256_model(model_file)

    scan_manager = _get_scan_manager(request)
    stage2 = scan_manager.stage2_classifier
    min_scan_dim = (
        int(payload.min_scan_dimension)
        if payload.min_scan_dimension is not None
        else int(settings.min_scan_dimension)
    )

    case = Case(
        name=payload.name.strip(),
        investigator=payload.investigator.strip(),
        target_path=str(target_dir),
        model_path=str(model_file),
        model_sha256=model_digest,
        stage2_active=stage2.is_active,
        stage2_model_sha256=stage2.model_sha256,
        provider=payload.provider.strip() or settings.default_provider,
        confidence_threshold=float(payload.confidence_threshold),
        min_scan_dimension=min_scan_dim,
        status="created",
        total_files_scanned=0,
        total_flagged=0,
        created_at=utcnow(),
        completed_at=None,
    )
    db.add(case)
    db.flush()

    db.add(
        AuditLog(
            case_id=case.id,
            event_type="case_created",
            details_json=json.dumps(
                {
                    "name": case.name,
                    "investigator": case.investigator,
                    "target_path": case.target_path,
                    "model_path": case.model_path,
                    "model_sha256": case.model_sha256,
                    "stage2_active": case.stage2_active,
                    "stage2_model_sha256": case.stage2_model_sha256,
                    "provider": case.provider,
                    "confidence_threshold": case.confidence_threshold,
                    "min_scan_dimension": case.min_scan_dimension,
                }
            ),
            created_at=utcnow(),
        )
    )
    db.commit()
    db.refresh(case)
    return case


@router.get("", response_model=list[CaseResponse])
def list_cases(db: Session = Depends(get_db)) -> list[Case]:
    """List all forensic triage cases ordered newest first."""
    stmt = select(Case).order_by(Case.created_at.desc(), Case.id.desc())
    return list(db.scalars(stmt).all())


@router.get("/{case_id}", response_model=CaseResponse)
def get_case(case_id: int, db: Session = Depends(get_db)) -> Case:
    """Retrieve metadata and current scan status for a single case."""
    case = db.get(Case, case_id)
    if case is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Case not found")
    return case


@router.patch("/{case_id}", response_model=CaseResponse)
def update_case(
    case_id: int,
    payload: CaseUpdate,
    db: Session = Depends(get_db),
) -> Case:
    """Update case name and/or investigator metadata with chain-of-custody audit logging."""
    case = db.get(Case, case_id)
    if case is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Case not found")

    changes: dict[str, dict[str, str]] = {}
    if payload.name is not None and payload.name.strip() != case.name:
        changes["name"] = {"previous": case.name, "new": payload.name.strip()}
        case.name = payload.name.strip()
    if payload.investigator is not None and payload.investigator.strip() != case.investigator:
        changes["investigator"] = {
            "previous": case.investigator,
            "new": payload.investigator.strip(),
        }
        case.investigator = payload.investigator.strip()

    if changes:
        db.add(
            AuditLog(
                case_id=case.id,
                event_type="case_updated",
                details_json=json.dumps(changes),
                created_at=utcnow(),
            )
        )
        db.commit()
        db.refresh(case)
    return case


@router.delete("/{case_id}", response_model=CaseDeleteResponse)
def delete_case(
    case_id: int,
    request: Request,
    db: Session = Depends(get_db),
) -> CaseDeleteResponse:
    """Cascade-delete a case and all its items/detections/audit logs; rejects running scans with 409."""
    case = db.get(Case, case_id)
    if case is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Case not found")

    scan_manager = _get_scan_manager(request)
    if scan_manager.is_running(case_id) or case.status == "running":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Cannot delete case while a scan is actively running. Pause the scan first.",
        )

    db.delete(case)
    db.commit()
    scan_manager.clear_case_state(case_id)
    return CaseDeleteResponse(deleted=True, case_id=case_id)


@router.get("/{case_id}/audit-logs", response_model=list[AuditLogResponse])
def list_case_audit_logs(case_id: int, db: Session = Depends(get_db)) -> list[AuditLog]:
    """Return chronological chain-of-custody audit log entries for a case."""
    if db.get(Case, case_id) is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Case not found")
    stmt = (
        select(AuditLog)
        .where(AuditLog.case_id == case_id)
        .order_by(AuditLog.created_at.asc(), AuditLog.id.asc())
    )
    return list(db.scalars(stmt).all())


@router.post("/{case_id}/scan/start", response_model=CaseResponse)
def start_case_scan(
    case_id: int,
    request: Request,
    video_sample_fps: float | None = Query(default=None, gt=0.0, le=30.0),
    body: ScanStartRequest | None = Body(default=None),
) -> Case:
    """Start a background read-only forensic scan for the specified case."""
    scan_manager = _get_scan_manager(request)
    fps = video_sample_fps or (body.video_sample_fps if body else None)
    try:
        return scan_manager.start_scan(case_id=case_id, video_sample_fps=fps, is_resume=False)
    except KeyError:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Case not found")
    except RuntimeError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc))


@router.post("/{case_id}/scan/pause", response_model=CaseResponse)
def pause_case_scan(case_id: int, request: Request) -> Case:
    """Signal an active scan to checkpoint and pause cleanly."""
    scan_manager = _get_scan_manager(request)
    try:
        return scan_manager.pause_scan(case_id=case_id)
    except KeyError:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Case not found")
    except RuntimeError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc))


@router.post("/{case_id}/scan/resume", response_model=CaseResponse)
def resume_case_scan(
    case_id: int,
    request: Request,
    video_sample_fps: float | None = Query(default=None, gt=0.0, le=30.0),
    body: ScanStartRequest | None = Body(default=None),
) -> Case:
    """Resume scanning from SQLite checkpoints, skipping already-processed evidence items."""
    scan_manager = _get_scan_manager(request)
    fps = video_sample_fps or (body.video_sample_fps if body else None)
    try:
        return scan_manager.start_scan(case_id=case_id, video_sample_fps=fps, is_resume=True)
    except KeyError:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Case not found")
    except RuntimeError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc))
