"""On-the-fly read-only image loading and bounding-box annotation renderer."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np

from app.db.models import Detection, EvidenceItem
from app.engine.disk_image import read_disk_image_member_bytes
from app.engine.extractors import (
    decode_image_rgb,
    extract_video_frame_at_ms,
    read_archive_member_bytes,
)

CLASS_COLORS_RGB: dict[str, tuple[int, int, int]] = {
    "pistol": (220, 38, 38),  # Crimson Red
    "handgun": (220, 38, 38),
    "long_gun": (147, 51, 234),  # Vivid Purple
    "knife": (234, 88, 12),   # Vivid Orange
    "bladed_weapon": (234, 88, 12),
}
FALLBACK_COLOR_RGB: tuple[int, int, int] = (2, 132, 199)  # Steel Blue


def load_evidence_image_rgb(item: EvidenceItem) -> np.ndarray:
    """Load the original RGB image for an EvidenceItem strictly read-only in memory."""
    source_path = Path(item.source_path)
    if not source_path.is_file():
        raise FileNotFoundError(f"Original evidence file not found: {source_path}")

    if item.media_type == "image":
        raw_bytes = source_path.read_bytes()
        return decode_image_rgb(raw_bytes)

    if item.media_type == "archive_image":
        if not item.archive_member:
            raise ValueError(f"EvidenceItem {item.id} is archive_image without archive_member")
        raw_member: str | None = None
        if item.exif_json:
            try:
                meta = json.loads(item.exif_json)
                if isinstance(meta, dict) and isinstance(meta.get("raw_archive_member"), str):
                    raw_member = meta["raw_archive_member"]
            except json.JSONDecodeError:
                pass
        raw_bytes = read_archive_member_bytes(
            source_path, item.archive_member, raw_member_path=raw_member
        )
        return decode_image_rgb(raw_bytes)

    if item.media_type == "disk_image_file":
        if not item.archive_member:
            raise ValueError(f"EvidenceItem {item.id} is disk_image_file without archive_member")
        raw_bytes = read_disk_image_member_bytes(source_path, item.archive_member)
        return decode_image_rgb(raw_bytes)

    if item.media_type == "video_frame":
        ts_ms = int(item.frame_timestamp_ms or 0)
        return extract_video_frame_at_ms(source_path, ts_ms)

    raise ValueError(f"Unsupported evidence media_type: {item.media_type}")


def draw_annotations_rgb(
    image_rgb: np.ndarray,
    detections: Sequence[Detection],
) -> np.ndarray:
    """Draw color-coded bounding boxes and labels on an in-memory RGB copy."""
    annotated = image_rgb.copy()
    img_h, img_w = annotated.shape[:2]
    thickness = max(2, int(round(min(img_h, img_w) / 280)))
    font_scale = max(0.5, min(1.0, min(img_h, img_w) / 750.0))

    for det in detections:
        x1 = int(np.clip(round(det.bbox_x1), 0, img_w - 1))
        y1 = int(np.clip(round(det.bbox_y1), 0, img_h - 1))
        x2 = int(np.clip(round(det.bbox_x2), 0, img_w - 1))
        y2 = int(np.clip(round(det.bbox_y2), 0, img_h - 1))

        color = CLASS_COLORS_RGB.get(det.stage1_class.lower(), FALLBACK_COLOR_RGB)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, thickness)

        label = f"{det.stage1_class} {det.stage1_conf:.2f}"
        if det.stage2_subtype:
            label = f"{label} ({det.stage2_subtype})"
        if det.review_status and det.review_status != "pending":
            label = f"{label} [{det.review_status}]"

        text_thickness = max(1, thickness - 1)
        (text_w, text_h), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, text_thickness
        )
        label_y1 = max(0, y1 - text_h - baseline - 6)
        label_y2 = min(img_h - 1, label_y1 + text_h + baseline + 6)
        label_x2 = min(img_w - 1, x1 + text_w + 10)

        cv2.rectangle(annotated, (x1, label_y1), (label_x2, label_y2), color, -1)
        cv2.putText(
            annotated,
            label,
            (x1 + 5, max(text_h + 2, label_y2 - baseline - 3)),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            text_thickness,
            cv2.LINE_AA,
        )

    return annotated


def render_evidence_preview_jpeg(
    item: EvidenceItem,
    detections: Sequence[Detection],
    max_width: int | None = None,
    jpeg_quality: int = 88,
) -> bytes:
    """Render an annotated JPEG preview on-the-fly from a read-only EvidenceItem."""
    image_rgb = load_evidence_image_rgb(item)
    annotated_rgb = draw_annotations_rgb(image_rgb, detections)

    if max_width is not None and annotated_rgb.shape[1] > max_width:
        scale = max_width / float(annotated_rgb.shape[1])
        new_h = max(1, int(round(annotated_rgb.shape[0] * scale)))
        annotated_rgb = cv2.resize(annotated_rgb, (max_width, new_h), interpolation=cv2.INTER_AREA)

    annotated_bgr = cv2.cvtColor(annotated_rgb, cv2.COLOR_RGB2BGR)
    ok, encoded = cv2.imencode(
        ".jpg",
        annotated_bgr,
        [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)],
    )
    if not ok:
        raise RuntimeError(f"Failed to encode JPEG preview for evidence_item {item.id}")
    return encoded.tobytes()
