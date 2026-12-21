"""Analyst detection and visual-cluster review endpoints with chain-of-custody audit logging."""

from __future__ import annotations

import json

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.database import get_db
from app.db.models import AuditLog, Case, Detection, EvidenceItem, utcnow
from app.schemas.detection import (
    ClusterReviewResponse,
    DetectionResponse,
    DetectionReviewUpdate,
)

router = APIRouter(tags=["detections"])


@router.patch("/api/detections/{detection_id}/review", response_model=DetectionResponse)
def review_detection(
    detection_id: int,
    payload: DetectionReviewUpdate,
    db: Session = Depends(get_db),
) -> Detection:
    """Update analyst verdict and notes for a detection and append an immutable audit log entry."""
    detection = db.get(Detection, detection_id)
    if detection is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Detection not found")

    previous_status = detection.review_status
    previous_notes = detection.analyst_notes
    now = utcnow()

    detection.review_status = payload.review_status
    detection.analyst_notes = payload.analyst_notes
    detection.reviewed_at = now

    db.add(
        AuditLog(
            case_id=detection.case_id,
            event_type="detection_reviewed",
            details_json=json.dumps(
                {
                    "detection_id": detection.id,
                    "evidence_item_id": detection.evidence_item_id,
                    "stage1_class": detection.stage1_class,
                    "stage1_conf": detection.stage1_conf,
                    "previous_status": previous_status,
                    "new_status": detection.review_status,
                    "previous_notes": previous_notes,
                    "analyst_notes": detection.analyst_notes,
                }
            ),
            created_at=now,
        )
    )
    db.commit()
    db.refresh(detection)
    return detection


@router.patch(
    "/api/cases/{case_id}/clusters/{cluster_id}/review",
    response_model=ClusterReviewResponse,
)
def review_cluster(
    case_id: int,
    cluster_id: str,
    payload: DetectionReviewUpdate,
    db: Session = Depends(get_db),
) -> ClusterReviewResponse:
    """Atomically bulk-update verdict & notes across all detections in a visual burst cluster."""
    if db.get(Case, case_id) is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Case not found")

    item_ids = list(
        db.scalars(
            select(EvidenceItem.id)
            .where(
                EvidenceItem.case_id == case_id,
                EvidenceItem.cluster_id == cluster_id,
            )
            .order_by(EvidenceItem.id.asc())
        ).all()
    )
    if not item_ids:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Cluster not found")

    detections = list(
        db.scalars(
            select(Detection)
            .where(
                Detection.case_id == case_id,
                Detection.evidence_item_id.in_(item_ids),
            )
            .order_by(Detection.id.asc())
        ).all()
    )

    now = utcnow()
    affected_det_ids: list[int] = []
    for det in detections:
        det.review_status = payload.review_status
        det.analyst_notes = payload.analyst_notes
        det.reviewed_at = now
        affected_det_ids.append(det.id)

    db.add(
        AuditLog(
            case_id=case_id,
            event_type="cluster_review",
            details_json=json.dumps(
                {
                    "cluster_id": cluster_id,
                    "review_status": payload.review_status,
                    "analyst_notes": payload.analyst_notes,
                    "updated_count": len(affected_det_ids),
                    "affected_detection_ids": affected_det_ids,
                    "affected_evidence_item_ids": item_ids,
                }
            ),
            created_at=now,
        )
    )
    db.commit()
    for det in detections:
        db.refresh(det)

    return ClusterReviewResponse(
        case_id=case_id,
        cluster_id=cluster_id,
        review_status=payload.review_status,
        analyst_notes=payload.analyst_notes,
        updated_count=len(affected_det_ids),
        affected_detection_ids=affected_det_ids,
        affected_evidence_item_ids=item_ids,
        detections=[DetectionResponse.model_validate(d) for d in detections],
    )
