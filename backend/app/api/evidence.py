"""Evidence listing (filterable/paginated/deduplicated), cross-case intelligence, and on-the-fly previews."""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Response, status
from sqlalchemy import and_, func, select
from sqlalchemy.orm import Session, selectinload

from app.api.search import build_match_item
from app.db.database import get_db
from app.db.models import Case, Detection, EvidenceItem
from app.engine.dedup import hamming_distance
from app.engine.renderer import render_evidence_preview_jpeg
from app.schemas.evidence import (
    CrossCaseMatchItem,
    CrossCaseMatchesResponse,
    EvidenceItemResponse,
    PaginatedEvidenceResponse,
)

router = APIRouter(tags=["evidence"])


def _compute_case_cluster_stats(
    db: Session, case_id: int, cluster_ids: set[str]
) -> tuple[dict[str, int], dict[str, int]]:
    """Return (cluster_size_map, cluster_flagged_count_map) for the requested clusters in a case."""
    if not cluster_ids:
        return {}, {}

    size_rows = db.execute(
        select(EvidenceItem.cluster_id, func.count(EvidenceItem.id))
        .where(
            EvidenceItem.case_id == case_id,
            EvidenceItem.cluster_id.in_(cluster_ids),
        )
        .group_by(EvidenceItem.cluster_id)
    ).all()
    size_map = {cid: int(cnt) for cid, cnt in size_rows if cid}

    flagged_rows = db.execute(
        select(EvidenceItem.cluster_id, func.count(func.distinct(Detection.evidence_item_id)))
        .join(Detection, Detection.evidence_item_id == EvidenceItem.id)
        .where(
            EvidenceItem.case_id == case_id,
            EvidenceItem.cluster_id.in_(cluster_ids),
        )
        .group_by(EvidenceItem.cluster_id)
    ).all()
    flagged_map = {cid: int(cnt) for cid, cnt in flagged_rows if cid}
    return size_map, flagged_map


@router.get("/api/cases/{case_id}/evidence", response_model=PaginatedEvidenceResponse)
def list_case_evidence(
    case_id: int,
    stage1_class: str | None = Query(default=None),
    stage2_subtype: str | None = Query(default=None),
    min_conf: float | None = Query(default=None, ge=0.0, le=1.0),
    review_status: Literal["pending", "confirmed", "false_alarm"] | None = Query(default=None),
    extension_mismatch: bool | None = Query(default=None),
    min_dimension: int | None = Query(default=None, ge=1, le=4096),
    flagged_only: bool = Query(default=False),
    collapse_duplicates: bool = Query(default=False),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=50, ge=1, le=500),
    db: Session = Depends(get_db),
) -> PaginatedEvidenceResponse:
    """List evidence items for a case with detection/mismatch/dimension/dedup filters and pagination."""
    if db.get(Case, case_id) is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Case not found")

    filters = [EvidenceItem.case_id == case_id]
    if extension_mismatch is not None:
        filters.append(EvidenceItem.extension_mismatch == extension_mismatch)
    if min_dimension is not None:
        filters.append(EvidenceItem.image_width.is_not(None))
        filters.append(EvidenceItem.image_height.is_not(None))
        filters.append(EvidenceItem.image_width >= min_dimension)
        filters.append(EvidenceItem.image_height >= min_dimension)

    detection_filters = []
    if stage1_class is not None:
        detection_filters.append(func.lower(Detection.stage1_class) == stage1_class.strip().lower())
    if stage2_subtype is not None:
        detection_filters.append(
            func.lower(Detection.stage2_subtype) == stage2_subtype.strip().lower()
        )
    if min_conf is not None:
        detection_filters.append(Detection.stage1_conf >= min_conf)
    if review_status is not None:
        detection_filters.append(Detection.review_status == review_status)

    if detection_filters:
        filters.append(EvidenceItem.detections.any(and_(*detection_filters)))
    elif flagged_only:
        filters.append(EvidenceItem.detections.any())

    if collapse_duplicates:
        all_stmt = (
            select(EvidenceItem)
            .options(selectinload(EvidenceItem.detections))
            .where(*filters)
            .order_by(EvidenceItem.id.asc())
        )
        all_items = list(db.scalars(all_stmt).all())
        for item in all_items:
            item.detections.sort(key=lambda d: d.stage1_conf, reverse=True)

        # Pick best representative per visual cluster (highest detection conf, tie-break lowest id)
        best_by_key: dict[str, EvidenceItem] = {}
        key_order: list[str] = []
        for item in all_items:
            key = item.cluster_id if item.cluster_id else f"__single_{item.id}"
            if key not in best_by_key:
                best_by_key[key] = item
                key_order.append(key)
            else:
                cur_best = best_by_key[key]
                cur_conf = cur_best.detections[0].stage1_conf if cur_best.detections else -1.0
                new_conf = item.detections[0].stage1_conf if item.detections else -1.0
                if new_conf > cur_conf:
                    best_by_key[key] = item

        collapsed_items = [best_by_key[k] for k in key_order]
        total = len(collapsed_items)
        offset = (page - 1) * page_size
        page_items = collapsed_items[offset : offset + page_size]
    else:
        count_stmt = select(func.count(EvidenceItem.id)).where(*filters)
        total = int(db.scalar(count_stmt) or 0)

        offset = (page - 1) * page_size
        items_stmt = (
            select(EvidenceItem)
            .options(selectinload(EvidenceItem.detections))
            .where(*filters)
            .order_by(EvidenceItem.id.asc())
            .offset(offset)
            .limit(page_size)
        )
        page_items = list(db.scalars(items_stmt).all())
        for item in page_items:
            item.detections.sort(key=lambda d: d.stage1_conf, reverse=True)

    cluster_ids = {it.cluster_id for it in page_items if it.cluster_id}
    size_map, flagged_map = _compute_case_cluster_stats(db, case_id, cluster_ids)

    response_items: list[EvidenceItemResponse] = []
    for item in page_items:
        model = EvidenceItemResponse.model_validate(item)
        if item.cluster_id:
            model.cluster_size = size_map.get(item.cluster_id, 1)
            model.cluster_flagged_count = flagged_map.get(item.cluster_id, 1 if item.detections else 0)
        else:
            model.cluster_size = 1
            model.cluster_flagged_count = 1 if item.detections else 0
        response_items.append(model)

    available_stage1_classes = [
        str(cls_name)
        for cls_name in db.scalars(
            select(Detection.stage1_class)
            .where(Detection.case_id == case_id)
            .distinct()
            .order_by(Detection.stage1_class.asc())
        ).all()
        if cls_name
    ]

    return PaginatedEvidenceResponse(
        total=total,
        page=page,
        page_size=page_size,
        items=response_items,
        available_stage1_classes=available_stage1_classes,
    )


@router.get(
    "/api/evidence/{item_id}/cross-case-matches",
    response_model=CrossCaseMatchesResponse,
)
def get_cross_case_matches(
    item_id: int,
    max_distance: int = Query(default=6, ge=0, le=64),
    db: Session = Depends(get_db),
) -> CrossCaseMatchesResponse:
    """Find artifacts in OTHER cases matching this item by exact SHA-256 or similar dHash."""
    item = db.get(EvidenceItem, item_id)
    if item is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Evidence item not found"
        )

    stmt = (
        select(EvidenceItem, Case)
        .join(Case, EvidenceItem.case_id == Case.id)
        .options(selectinload(EvidenceItem.detections))
        .where(EvidenceItem.case_id != item.case_id)
    )
    others = db.execute(stmt).all()

    scored: list[tuple[int, int, int, CrossCaseMatchItem]] = []
    for other, other_case in others:
        exact_sha = other.sha256 == item.sha256
        dist: int | None = None
        if item.dhash and other.dhash:
            try:
                dist = hamming_distance(item.dhash, other.dhash)
            except ValueError:
                dist = None

        if exact_sha:
            scored.append(
                (
                    0,
                    -other_case.id,
                    other.id,
                    build_match_item(
                        other,
                        other_case,
                        match_type="exact_sha256",
                        distance=dist if dist is not None else 0,
                    ),
                )
            )
        elif dist is not None and dist <= max_distance:
            scored.append(
                (
                    1 + dist,
                    -other_case.id,
                    other.id,
                    build_match_item(
                        other,
                        other_case,
                        match_type="similar_dhash",
                        distance=dist,
                    ),
                )
            )

    scored.sort(key=lambda t: (t[0], t[1], t[2]))
    matches = [entry[3] for entry in scored]
    return CrossCaseMatchesResponse(
        item_id=item.id,
        case_id=item.case_id,
        sha256=item.sha256,
        dhash=item.dhash,
        total_matches=len(matches),
        matches=matches,
    )


@router.get("/api/evidence/{item_id}/preview")
def get_evidence_preview(
    item_id: int,
    max_width: int | None = Query(default=None, ge=64, le=4096),
    db: Session = Depends(get_db),
) -> Response:
    """Render annotated bounding boxes on-the-fly from the read-only source and return JPEG."""
    stmt = (
        select(EvidenceItem)
        .options(selectinload(EvidenceItem.detections))
        .where(EvidenceItem.id == item_id)
    )
    item = db.scalar(stmt)
    if item is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Evidence item not found"
        )

    detections = sorted(item.detections, key=lambda d: d.stage1_conf, reverse=True)
    try:
        jpeg_bytes = render_evidence_preview_jpeg(
            item=item,
            detections=detections,
            max_width=max_width,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc))
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to render evidence preview: {exc}",
        )

    return Response(
        content=jpeg_bytes,
        media_type="image/jpeg",
        headers={"Cache-Control": "no-store"},
    )
