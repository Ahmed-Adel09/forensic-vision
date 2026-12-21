"""Cross-case SHA-256 hash and perceptual dHash similarity search endpoints."""

from __future__ import annotations

import re

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from app.db.database import get_db
from app.db.models import Case, EvidenceItem
from app.engine.dedup import hamming_distance, normalize_dhash
from app.schemas.evidence import CrossCaseMatchItem

router = APIRouter(prefix="/api/search", tags=["search"])

_HEX_RE = re.compile(r"^[0-9a-f]+$")


def build_match_item(
    item: EvidenceItem,
    case: Case,
    match_type: str,
    distance: int | None = None,
) -> CrossCaseMatchItem:
    """Serialize an EvidenceItem + Case pair into a CrossCaseMatchItem."""
    dets = sorted(item.detections, key=lambda d: d.stage1_conf, reverse=True)
    top = dets[0] if dets else None
    return CrossCaseMatchItem(
        case_id=case.id,
        case_name=case.name,
        case_status=case.status,
        evidence_item_id=item.id,
        source_path=item.source_path,
        archive_member=item.archive_member,
        media_type=item.media_type,
        sha256=item.sha256,
        dhash=item.dhash,
        match_type=match_type,
        hamming_distance=distance,
        extension_mismatch=item.extension_mismatch,
        detections_count=len(dets),
        top_class=top.stage1_class if top else None,
        top_conf=top.stage1_conf if top else None,
    )


@router.get("/hash", response_model=list[CrossCaseMatchItem])
def search_by_sha256(
    sha256: str = Query(..., min_length=8, max_length=64),
    limit: int = Query(default=100, ge=1, le=500),
    db: Session = Depends(get_db),
) -> list[CrossCaseMatchItem]:
    """Search across all forensic cases by exact SHA-256 or >= 8-char hex prefix."""
    prefix = sha256.strip().lower()
    if len(prefix) < 8 or not _HEX_RE.match(prefix):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="sha256 query must be at least 8 hexadecimal characters.",
        )

    stmt = (
        select(EvidenceItem, Case)
        .join(Case, EvidenceItem.case_id == Case.id)
        .options(selectinload(EvidenceItem.detections))
        .where(EvidenceItem.sha256.like(f"{prefix}%"))
        .order_by(Case.id.desc(), EvidenceItem.id.asc())
        .limit(limit)
    )
    rows = db.execute(stmt).all()
    match_kind = "exact_sha256" if len(prefix) == 64 else "prefix_sha256"
    return [build_match_item(item, case, match_type=match_kind, distance=0) for item, case in rows]


@router.get("/similar", response_model=list[CrossCaseMatchItem])
def search_by_similar_dhash(
    dhash: str = Query(..., min_length=16, max_length=16),
    max_distance: int = Query(default=6, ge=0, le=64),
    limit: int = Query(default=100, ge=1, le=500),
    db: Session = Depends(get_db),
) -> list[CrossCaseMatchItem]:
    """Search across all cases for perceptually similar artifacts within Hamming distance."""
    try:
        query_hash = normalize_dhash(dhash)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))

    stmt = (
        select(EvidenceItem, Case)
        .join(Case, EvidenceItem.case_id == Case.id)
        .options(selectinload(EvidenceItem.detections))
        .where(EvidenceItem.dhash.is_not(None))
    )
    rows = db.execute(stmt).all()

    scored: list[tuple[int, int, int, CrossCaseMatchItem]] = []
    for item, case in rows:
        if not item.dhash:
            continue
        try:
            dist = hamming_distance(query_hash, item.dhash)
        except ValueError:
            continue
        if dist <= max_distance:
            scored.append(
                (
                    dist,
                    -case.id,
                    item.id,
                    build_match_item(
                        item,
                        case,
                        match_type="exact_dhash" if dist == 0 else "similar_dhash",
                        distance=dist,
                    ),
                )
            )

    scored.sort(key=lambda t: (t[0], t[1], t[2]))
    return [entry[3] for entry in scored[:limit]]
