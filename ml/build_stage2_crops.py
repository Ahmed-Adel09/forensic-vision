#!/usr/bin/env python3
"""Build a leakage-free train/val/test Stage 2 classification crop dataset.

Extracts crops from either:
  1. Ground-truth YOLO label `.txt` files (with class IDs mapped via `--class-map` or `--data-yaml`), OR
  2. A Stage 1 ONNX detector (`--stage1-model`) for hard-negative / icon crop mining.

Uses the exact same neutral-gray `(128, 128, 128)` alpha compositing and `0.10` symmetric
crop padding as the FastAPI backend (`extractors.py` + `classifier.py`), and enforces strict
image-level SHA-256 deduplication so NO two crops from the same source image ever cross splits.

Examples:
    # From YOLO ground-truth dataset
    python ml/build_stage2_crops.py \
        --images-dir data/weapons/images \
        --labels-dir data/weapons/labels \
        --data-yaml ml/data.yaml \
        --output-dir ml/stage2_crops

    # Mine hard-negative crops from clean/icon folders using Stage 1 ONNX
    python ml/build_stage2_crops.py \
        --images-dir data/hard_negatives/icons \
        --stage1-model models/stage1/best.onnx \
        --force-class graphic_icon \
        --output-dir ml/stage2_crops_icons
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from PIL import Image, ImageOps

ML_DIR = Path(__file__).resolve().parent
REPO_ROOT = ML_DIR.parent
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.engine.classifier import DEFAULT_STAGE2_CROP_PADDING, crop_detection_rgb
from app.engine.detector import Stage1Detector
from app.engine.extractors import ALPHA_COMPOSITE_BG_RGB, decode_image_with_metadata

IMAGE_EXTENSIONS: frozenset[str] = frozenset(
    {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
)
SPLIT_RATIOS: dict[str, float] = {"train": 0.70, "val": 0.15, "test": 0.15}


@dataclass(frozen=True)
class CropBox:
    """Single bounding box in pixel xyxy coordinates with its Stage 2 class label."""

    class_name: str
    bbox_xyxy: tuple[float, float, float, float]
    source_conf: float = 1.0


@dataclass(frozen=True)
class SourceImageGroup:
    """All crops originating from one deduplicated source image (unit of splitting)."""

    image_path: Path
    source_sha256: str
    width: int
    height: int
    has_alpha: bool
    crops: tuple[CropBox, ...]

    @property
    def primary_bucket(self) -> str:
        counts: dict[str, int] = {}
        for crop in self.crops:
            counts[crop.class_name] = counts.get(crop.class_name, 0) + 1
        return sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]


def compute_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def discover_images(root: Path) -> list[Path]:
    return sorted(
        (p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS),
        key=lambda p: p.relative_to(root).as_posix().lower(),
    )


def load_class_map(
    class_map_path: Path | None = None,
    data_yaml_path: Path | None = None,
) -> dict[int, str]:
    """Load integer class ID -> class name mapping from JSON or YOLO data.yaml."""
    if class_map_path is not None:
        raw = json.loads(class_map_path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            return {int(k): str(v).strip() for k, v in raw.items()}
        if isinstance(raw, list):
            return {idx: str(v).strip() for idx, v in enumerate(raw)}
        raise ValueError(f"Unsupported --class-map format: {class_map_path}")

    if data_yaml_path is not None:
        parsed = yaml.safe_load(data_yaml_path.read_text(encoding="utf-8")) or {}
        names = parsed.get("names", {})
        if isinstance(names, dict):
            return {int(k): str(v).strip() for k, v in names.items()}
        if isinstance(names, list):
            return {idx: str(v).strip() for idx, v in enumerate(names)}

    return {0: "pistol", 1: "knife"}


def parse_yolo_boxes(
    label_path: Path,
    img_width: int,
    img_height: int,
    class_map: dict[int, str],
    force_class: str | None = None,
) -> list[CropBox]:
    """Convert normalized YOLO label lines into pixel xyxy CropBox entries."""
    if not label_path.is_file():
        return []

    boxes: list[CropBox] = []
    for raw_line in label_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) < 5:
            continue
        try:
            cls_id = int(float(parts[0]))
            xc, yc, bw, bh = (float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4]))
        except ValueError:
            continue
        if bw <= 0.0 or bh <= 0.0:
            continue

        x1 = (xc - bw / 2.0) * img_width
        y1 = (yc - bh / 2.0) * img_height
        x2 = (xc + bw / 2.0) * img_width
        y2 = (yc + bh / 2.0) * img_height
        label = force_class or class_map.get(cls_id, f"class_{cls_id}")
        boxes.append(CropBox(class_name=label, bbox_xyxy=(x1, y1, x2, y2), source_conf=1.0))

    return boxes


def _allocate_split_counts(total: int, ratios: dict[str, float]) -> dict[str, int]:
    if total <= 0:
        return {"train": 0, "val": 0, "test": 0}
    if total == 1:
        return {"train": 1, "val": 0, "test": 0}
    if total == 2:
        return {"train": 1, "val": 1, "test": 0}

    raw = {k: total * v for k, v in ratios.items()}
    counts = {k: int(math.floor(val)) for k, val in raw.items()}
    rem = total - sum(counts.values())
    order = sorted(ratios.keys(), key=lambda k: (raw[k] - counts[k], ratios[k]), reverse=True)
    for k in order[:rem]:
        counts[k] += 1

    for split in ("val", "test"):
        if counts[split] == 0 and counts["train"] > 1:
            counts[split] += 1
            counts["train"] -= 1
    return counts


def split_source_groups_leakage_free(
    groups: list[SourceImageGroup],
    seed: int = 42,
    ratios: dict[str, float] | None = None,
) -> dict[str, list[SourceImageGroup]]:
    """Split SourceImageGroups into train/val/test stratified by primary class with ZERO image leakage."""
    split_ratios = ratios or SPLIT_RATIOS
    rng = random.Random(seed)

    by_bucket: dict[str, list[SourceImageGroup]] = {}
    for grp in groups:
        by_bucket.setdefault(grp.primary_bucket, []).append(grp)

    splits: dict[str, list[SourceImageGroup]] = {"train": [], "val": [], "test": []}
    small_pool: list[SourceImageGroup] = []

    for bucket in sorted(by_bucket.keys()):
        bucket_items = sorted(by_bucket[bucket], key=lambda g: g.source_sha256)
        rng.shuffle(bucket_items)
        if len(bucket_items) < 3:
            small_pool.extend(bucket_items)
            continue
        counts = _allocate_split_counts(len(bucket_items), split_ratios)
        n_train = counts["train"]
        n_val = counts["val"]
        splits["train"].extend(bucket_items[:n_train])
        splits["val"].extend(bucket_items[n_train : n_train + n_val])
        splits["test"].extend(bucket_items[n_train + n_val :])

    if small_pool:
        small_pool.sort(key=lambda g: g.source_sha256)
        rng.shuffle(small_pool)
        counts = _allocate_split_counts(len(small_pool), split_ratios)
        n_train = counts["train"]
        n_val = counts["val"]
        splits["train"].extend(small_pool[:n_train])
        splits["val"].extend(small_pool[n_train : n_train + n_val])
        splits["test"].extend(small_pool[n_train + n_val :])

    # Hard invariant: zero source image SHA-256 overlap across any pair of splits
    sha_sets = {s: {g.source_sha256 for g in lst} for s, lst in splits.items()}
    assert sha_sets["train"].isdisjoint(sha_sets["val"]), "Split leakage detected: train/val overlap!"
    assert sha_sets["train"].isdisjoint(sha_sets["test"]), "Split leakage detected: train/test overlap!"
    assert sha_sets["val"].isdisjoint(sha_sets["test"]), "Split leakage detected: val/test overlap!"

    return splits


def build_stage2_crop_dataset(
    images_dir: Path,
    output_dir: Path,
    labels_dir: Path | None = None,
    stage1_model: Path | None = None,
    stage1_conf: float = 0.35,
    class_map: dict[int, str] | None = None,
    force_class: str | None = None,
    crop_padding: float = DEFAULT_STAGE2_CROP_PADDING,
    min_crop_size: int = 16,
    seed: int = 42,
) -> dict[str, Any]:
    """Extract padded RGB crops and write a leakage-free train/val/test classification dataset."""
    images_dir = images_dir.resolve()
    output_dir = output_dir.resolve()
    if not images_dir.is_dir():
        raise FileNotFoundError(f"Images directory not found: {images_dir}")

    detector: Stage1Detector | None = None
    if stage1_model is not None:
        detector = Stage1Detector(model_path=stage1_model, provider="CPUExecutionProvider")

    resolved_map = class_map or {0: "pistol", 1: "knife"}
    seen_shas: set[str] = set()
    groups: list[SourceImageGroup] = []
    skipped_duplicates = 0
    skipped_unreadable = 0

    for img_path in discover_images(images_dir):
        sha = compute_sha256(img_path)
        if sha in seen_shas:
            skipped_duplicates += 1
            continue

        try:
            decoded = decode_image_with_metadata(
                img_path.read_bytes(), alpha_bg_rgb=ALPHA_COMPOSITE_BG_RGB
            )
        except Exception:
            skipped_unreadable += 1
            continue

        boxes: list[CropBox] = []
        if detector is not None:
            dets, _ = detector.detect(decoded.image_rgb, conf_threshold=stage1_conf)
            for det in dets:
                label = force_class or det.class_name
                boxes.append(
                    CropBox(
                        class_name=label,
                        bbox_xyxy=(det.bbox_x1, det.bbox_y1, det.bbox_x2, det.bbox_y2),
                        source_conf=det.confidence,
                    )
                )
        else:
            lbl_path: Path | None = None
            if labels_dir is not None:
                rel_lbl = (labels_dir / img_path.relative_to(images_dir)).with_suffix(".txt")
                flat_lbl = labels_dir / f"{img_path.stem}.txt"
                lbl_path = rel_lbl if rel_lbl.is_file() else flat_lbl
            else:
                lbl_path = img_path.with_suffix(".txt")

            if lbl_path is not None and lbl_path.is_file():
                boxes = parse_yolo_boxes(
                    label_path=lbl_path,
                    img_width=decoded.width,
                    img_height=decoded.height,
                    class_map=resolved_map,
                    force_class=force_class,
                )

        if not boxes:
            continue

        seen_shas.add(sha)
        groups.append(
            SourceImageGroup(
                image_path=img_path,
                source_sha256=sha,
                width=decoded.width,
                height=decoded.height,
                has_alpha=decoded.has_alpha,
                crops=tuple(boxes),
            )
        )

    splits = split_source_groups_leakage_free(groups=groups, seed=seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    for split_name in ("train", "val", "test"):
        (output_dir / split_name).mkdir(parents=True, exist_ok=True)

    manifest_rows: list[dict[str, Any]] = []
    split_counts: dict[str, dict[str, int]] = {"train": {}, "val": {}, "test": {}}
    split_source_shas: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    skipped_small_crops = 0

    for split_name in ("train", "val", "test"):
        for grp in splits[split_name]:
            decoded = decode_image_with_metadata(
                grp.image_path.read_bytes(), alpha_bg_rgb=ALPHA_COMPOSITE_BG_RGB
            )
            for idx, box in enumerate(grp.crops):
                crop_rgb = crop_detection_rgb(
                    image_rgb=decoded.image_rgb,
                    bbox_xyxy=box.bbox_xyxy,
                    padding=crop_padding,
                )
                if crop_rgb is None or min(crop_rgb.shape[0], crop_rgb.shape[1]) < min_crop_size:
                    skipped_small_crops += 1
                    continue

                cls_dir = output_dir / split_name / box.class_name
                cls_dir.mkdir(parents=True, exist_ok=True)
                crop_name = f"{grp.image_path.stem}_{grp.source_sha256[:10]}_c{idx:02d}.jpg"
                crop_path = cls_dir / crop_name
                Image.fromarray(crop_rgb, mode="RGB").save(crop_path, format="JPEG", quality=95)

                split_counts[split_name][box.class_name] = (
                    split_counts[split_name].get(box.class_name, 0) + 1
                )
                split_source_shas[split_name].add(grp.source_sha256)
                manifest_rows.append(
                    {
                        "crop_filename": f"{split_name}/{box.class_name}/{crop_name}",
                        "split": split_name,
                        "class_name": box.class_name,
                        "source_image": grp.image_path.name,
                        "source_sha256": grp.source_sha256,
                        "crop_width": int(crop_rgb.shape[1]),
                        "crop_height": int(crop_rgb.shape[0]),
                        "bbox_x1": round(box.bbox_xyxy[0], 2),
                        "bbox_y1": round(box.bbox_xyxy[1], 2),
                        "bbox_x2": round(box.bbox_xyxy[2], 2),
                        "bbox_y2": round(box.bbox_xyxy[3], 2),
                        "source_conf": round(box.source_conf, 4),
                    }
                )

    manifest_path = output_dir / "crop_manifest.csv"
    fieldnames = [
        "crop_filename",
        "split",
        "class_name",
        "source_image",
        "source_sha256",
        "crop_width",
        "crop_height",
        "bbox_x1",
        "bbox_y1",
        "bbox_x2",
        "bbox_y2",
        "source_conf",
    ]
    with manifest_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(manifest_rows)

    summary = {
        "crop_padding": crop_padding,
        "alpha_composite_bg_rgb": list(ALPHA_COMPOSITE_BG_RGB),
        "min_crop_size": min_crop_size,
        "seed": seed,
        "source_images_used": len(groups),
        "total_crops": len(manifest_rows),
        "skipped_duplicates": skipped_duplicates,
        "skipped_unreadable": skipped_unreadable,
        "skipped_small_crops": skipped_small_crops,
        "split_source_image_counts": {k: len(v) for k, v in split_source_shas.items()},
        "split_class_crop_counts": split_counts,
        "zero_split_leakage_verified": (
            split_source_shas["train"].isdisjoint(split_source_shas["val"])
            and split_source_shas["train"].isdisjoint(split_source_shas["test"])
            and split_source_shas["val"].isdisjoint(split_source_shas["test"])
        ),
    }
    (output_dir / "dataset_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a leakage-free Stage 2 crop classification dataset matching backend preprocessing."
    )
    parser.add_argument("--images-dir", type=Path, required=True, help="Root directory of source images.")
    parser.add_argument(
        "--labels-dir",
        type=Path,
        default=None,
        help="Optional directory of YOLO .txt label files (defaults to sibling .txt beside images).",
    )
    parser.add_argument(
        "--stage1-model",
        type=Path,
        default=None,
        help="Optional Stage 1 ONNX model to extract crops from detections instead of YOLO labels.",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.35,
        help="Stage 1 confidence threshold when --stage1-model is provided (default: 0.35).",
    )
    parser.add_argument(
        "--class-map",
        type=Path,
        default=None,
        help="Optional JSON file mapping integer YOLO class IDs to Stage 2 class names.",
    )
    parser.add_argument(
        "--data-yaml",
        type=Path,
        default=None,
        help="Optional YOLO data.yaml supplying class names.",
    )
    parser.add_argument(
        "--force-class",
        type=str,
        default=None,
        help="Assign all extracted crops to a single class (useful for mining graphic_icon or non_weapon_false_positive).",
    )
    parser.add_argument(
        "--crop-padding",
        type=float,
        default=DEFAULT_STAGE2_CROP_PADDING,
        help="Symmetric bounding-box padding ratio matching backend STAGE2_CROP_PADDING (default: 0.10).",
    )
    parser.add_argument(
        "--min-crop-size",
        type=int,
        default=16,
        help="Skip crops narrower or shorter than this many pixels (default: 16).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for deterministic image-level splitting (default: 42).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Destination folder receiving train/val/test class subdirectories, crop_manifest.csv, and dataset_summary.json.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    class_map = load_class_map(class_map_path=args.class_map, data_yaml_path=args.data_yaml)
    summary = build_stage2_crop_dataset(
        images_dir=args.images_dir,
        output_dir=args.output_dir,
        labels_dir=args.labels_dir,
        stage1_model=args.stage1_model,
        stage1_conf=args.conf,
        class_map=class_map,
        force_class=args.force_class,
        crop_padding=args.crop_padding,
        min_crop_size=args.min_crop_size,
        seed=args.seed,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
