"""Automated Stage 1 v2 YOLO dataset builder for Forensic Vision AI.

Builds a leakage-free YOLO dataset aligned strictly with ``ml/dataset_spec.md``:
  0: handgun        (remapped from v1 0: pistol)
  1: long_gun       (optional pluggable YOLO folder via --long-gun-dir)
  2: bladed_weapon  (remapped from v1 1: knife)

Combines:
  1. Existing local positive/negative YOLO splits (--base-dataset, preserving split boundaries)
  2. Optional long_gun YOLO dataset (--long-gun-dir, remapping boxes to class 1)
  3. Automated COCO val2017 real-world hard negatives (--download-coco-val, strictly excluding
     COCO category ``knife`` (id 49) while prioritizing handheld confusers)
  4. Programmatic flat-icon / UI graphic hard negatives (--synthetic-icons, Pillow + NumPy only,
     alpha-composited onto neutral gray (128, 128, 128), white, dark-mode, and colored backgrounds)
  5. Optional extra local non-weapon folders (--extra-negatives-dir)

Usable both locally (Windows/Linux/macOS) and directly inside Google Colab.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import logging
import math
import random
import shutil
import sys
import urllib.request
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageOps

logger = logging.getLogger("prepare_v2_dataset")

# --- Strict Taxonomy Contract (matches ml/dataset_spec.md) ---
V2_CLASS_NAMES: dict[int, str] = {
    0: "handgun",
    1: "long_gun",
    2: "bladed_weapon",
}
V1_TO_V2_REMAP: dict[int, int] = {
    0: 0,  # pistol -> handgun
    1: 2,  # knife  -> bladed_weapon
}
CLASS_NAME_TO_V2_ID: dict[str, int] = {
    "pistol": 0,
    "handgun": 0,
    "gun": 0,
    "revolver": 0,
    "long_gun": 1,
    "long gun": 1,
    "rifle": 1,
    "shotgun": 1,
    "knife": 2,
    "bladed_weapon": 2,
    "bladed weapon": 2,
    "blade": 2,
}

# --- Preprocessing Parity with backend/app/engine/extractors.py ---
ALPHA_COMPOSITE_BG_RGB: tuple[int, int, int] = (128, 128, 128)
ALPHA_PIL_MODES: frozenset[str] = frozenset({"RGBA", "LA", "PA", "RGBa", "La"})
IMAGE_EXTENSIONS: frozenset[str] = frozenset(
    {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
)
SPLITS: tuple[str, str, str] = ("train", "val", "test")
DEFAULT_SPLIT_RATIOS: tuple[float, float, float] = (0.70, 0.15, 0.15)

# --- COCO val2017 Hard-Negative Configuration ---
COCO_VAL2017_IMAGES_URL = "http://images.cocodataset.org/zips/val2017.zip"
COCO_ANNOTATIONS_URL = (
    "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
)
COCO_EXCLUDED_CATEGORY_IDS: frozenset[int] = frozenset({49})  # 49 = knife
COCO_EXCLUDED_CATEGORY_NAMES: frozenset[str] = frozenset({"knife"})
COCO_HANDHELD_CONFUSER_NAMES: frozenset[str] = frozenset(
    {
        "cell phone",
        "remote",
        "hair drier",
        "bottle",
        "fork",
        "spoon",
        "scissors",
        "umbrella",
        "handbag",
        "baseball bat",
    }
)

# --- Synthetic Icon Generation Palettes ---
_DARK_MODE_BGS: tuple[tuple[int, int, int], ...] = (
    (15, 23, 42),
    (24, 24, 27),
    (30, 41, 59),
    (17, 24, 39),
    (28, 25, 23),
)
_COLORED_SLIDE_BGS: tuple[tuple[int, int, int], ...] = (
    (239, 246, 255),
    (236, 253, 245),
    (254, 243, 199),
    (243, 232, 255),
    (224, 242, 254),
    (241, 245, 249),
    (30, 58, 138),
    (15, 118, 110),
    (88, 28, 135),
    (51, 65, 85),
)
_ICON_FG_LIGHT_BG_COLORS: tuple[tuple[int, int, int], ...] = (
    (15, 23, 42),
    (30, 41, 59),
    (51, 65, 85),
    (37, 99, 235),
    (14, 116, 144),
    (22, 163, 74),
    (217, 119, 6),
    (220, 38, 38),
    (124, 58, 237),
    (71, 85, 105),
)
_ICON_FG_DARK_BG_COLORS: tuple[tuple[int, int, int], ...] = (
    (248, 250, 252),
    (226, 232, 240),
    (56, 189, 248),
    (52, 211, 153),
    (251, 191, 36),
    (244, 114, 182),
    (167, 139, 250),
    (248, 113, 113),
)
_SYNTHETIC_ICON_KINDS: tuple[str, ...] = (
    "battery",
    "chevron",
    "compass",
    "arrow",
    "checkmark",
    "ui_badge",
    "geometric_diagram",
    "robot_device",
)
_PRESET_ICON_SIZES: tuple[tuple[int, int], ...] = (
    (128, 128),
    (160, 160),
    (192, 192),
    (224, 224),
    (256, 256),
    (320, 240),
    (320, 320),
    (384, 384),
    (480, 360),
    (512, 512),
    (640, 480),
    (640, 640),
)


@dataclass
class BuildCounters:
    """Tracks dataset assembly counts and provenance across all sources."""

    split_images: dict[str, int] = field(
        default_factory=lambda: {s: 0 for s in SPLITS}
    )
    split_positives: dict[str, int] = field(
        default_factory=lambda: {s: 0 for s in SPLITS}
    )
    split_negatives: dict[str, int] = field(
        default_factory=lambda: {s: 0 for s in SPLITS}
    )
    split_class_instances: dict[str, dict[str, int]] = field(
        default_factory=lambda: {
            s: {name: 0 for name in V2_CLASS_NAMES.values()} for s in SPLITS
        }
    )
    split_class_images: dict[str, dict[str, int]] = field(
        default_factory=lambda: {
            s: {name: 0 for name in V2_CLASS_NAMES.values()} for s in SPLITS
        }
    )
    source_buckets: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    split_source_buckets: dict[str, dict[str, int]] = field(
        default_factory=lambda: {s: defaultdict(int) for s in SPLITS}
    )
    skipped_duplicates: int = 0
    skipped_corrupt_images: int = 0
    skipped_missing_labels: int = 0
    skipped_invalid_label_lines: int = 0
    alpha_composited_images: int = 0
    split_hashes: dict[str, set[str]] = field(
        default_factory=lambda: {s: set() for s in SPLITS}
    )
    coco_stats: dict[str, Any] = field(default_factory=dict)
    synthetic_bg_counts: dict[str, int] = field(
        default_factory=lambda: defaultdict(int)
    )
    synthetic_kind_counts: dict[str, int] = field(
        default_factory=lambda: defaultdict(int)
    )
    notes: list[str] = field(default_factory=list)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def has_alpha_channel(img: Image.Image) -> bool:
    if img.mode in ALPHA_PIL_MODES:
        return True
    return img.mode == "P" and "transparency" in img.info


def composite_alpha_to_rgb(
    img: Image.Image, bg_rgb: tuple[int, int, int] = ALPHA_COMPOSITE_BG_RGB
) -> Image.Image:
    """Composite any transparent PIL image onto a solid RGB background."""
    rgba = img.convert("RGBA")
    bg = Image.new("RGBA", rgba.size, (*bg_rgb, 255))
    return Image.alpha_composite(bg, rgba).convert("RGB")


def prepare_image_bytes(
    src_path: Path,
    bg_rgb: tuple[int, int, int] = ALPHA_COMPOSITE_BG_RGB,
) -> tuple[bytes, str, bool]:
    """Validate an image and return ``(output_bytes, suffix, was_alpha_composited)``.

    Non-transparent images are kept byte-identical to avoid lossy recompression.
    Images with alpha transparency are EXIF-transposed and composited onto
    ``bg_rgb`` (default neutral gray ``(128, 128, 128)`` matching ``extractors.py``).
    """
    raw = src_path.read_bytes()
    with Image.open(io.BytesIO(raw)) as img:
        img.load()
        if img.width <= 0 or img.height <= 0:
            raise ValueError(f"Invalid image dimensions: {img.width}x{img.height}")

        if has_alpha_channel(img):
            oriented = ImageOps.exif_transpose(img)
            rgb = composite_alpha_to_rgb(oriented, bg_rgb=bg_rgb)
            buf = io.BytesIO()
            rgb.save(buf, format="PNG")
            return buf.getvalue(), ".png", True

        suffix = src_path.suffix.lower()
        if suffix not in IMAGE_EXTENSIONS:
            rgb = ImageOps.exif_transpose(img).convert("RGB")
            buf = io.BytesIO()
            rgb.save(buf, format="JPEG", quality=95)
            return buf.getvalue(), ".jpg", False
        return raw, suffix, False


def load_base_class_remap(base_dir: Path) -> dict[int, int]:
    """Resolve class ID remapping from ``base_dir/data.yaml`` if present, else v1 -> v2 default."""
    yaml_path = base_dir / "data.yaml"
    if not yaml_path.is_file():
        return dict(V1_TO_V2_REMAP)

    try:
        parsed = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
    except Exception as exc:
        logger.warning("Could not parse %s (%s); using default v1->v2 remap.", yaml_path, exc)
        return dict(V1_TO_V2_REMAP)

    names = parsed.get("names")
    remap: dict[int, int] = {}
    if isinstance(names, dict):
        items = [(int(k), str(v)) for k, v in names.items()]
    elif isinstance(names, list):
        items = [(idx, str(v)) for idx, v in enumerate(names)]
    else:
        return dict(V1_TO_V2_REMAP)

    for src_id, raw_name in items:
        key = raw_name.strip().lower().replace("-", "_")
        if key in CLASS_NAME_TO_V2_ID:
            remap[src_id] = CLASS_NAME_TO_V2_ID[key]
        else:
            logger.warning(
                "Unrecognized class %d:%r in %s; boxes of this class will be dropped.",
                src_id,
                raw_name,
                yaml_path,
            )

    return remap or dict(V1_TO_V2_REMAP)


def remap_yolo_label_lines(
    raw_text: str,
    class_remap: dict[int, int] | None = None,
    force_class_id: int | None = None,
) -> tuple[list[str], list[int], int]:
    """Parse and remap YOLO bounding-box lines.

    Returns ``(remapped_lines, class_ids, skipped_invalid_count)``.
    """
    remapped_lines: list[str] = []
    class_ids: list[int] = []
    skipped_invalid = 0

    for raw_line in raw_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) < 5:
            skipped_invalid += 1
            continue
        try:
            src_cls = int(float(parts[0]))
            cx, cy, bw, bh = (float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4]))
        except ValueError:
            skipped_invalid += 1
            continue

        if not (
            math.isfinite(cx)
            and math.isfinite(cy)
            and math.isfinite(bw)
            and math.isfinite(bh)
        ):
            skipped_invalid += 1
            continue

        if bw <= 0.0 or bh <= 0.0 or cx < 0.0 or cx > 1.0 or cy < 0.0 or cy > 1.0:
            skipped_invalid += 1
            continue

        # Clamp slight numerical overshoot on width/height into (0, 1]
        bw = min(bw, 1.0)
        bh = min(bh, 1.0)

        if force_class_id is not None:
            dst_cls = force_class_id
        elif class_remap is not None:
            if src_cls not in class_remap:
                skipped_invalid += 1
                continue
            dst_cls = class_remap[src_cls]
        else:
            dst_cls = src_cls

        remapped_lines.append(f"{dst_cls} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
        class_ids.append(dst_cls)

    return remapped_lines, class_ids, skipped_invalid


def assign_deterministic_splits(
    items: list[Any],
    seed: int = 42,
    ratios: tuple[float, float, float] = DEFAULT_SPLIT_RATIOS,
) -> dict[str, list[Any]]:
    """Deterministically partition a list into ``train`` / ``val`` / ``test`` splits."""
    n = len(items)
    if n == 0:
        return {"train": [], "val": [], "test": []}

    rng = random.Random(seed)
    shuffled = list(items)
    rng.shuffle(shuffled)

    if n == 1:
        return {"train": shuffled, "val": [], "test": []}
    if n == 2:
        return {"train": shuffled[:1], "val": shuffled[1:2], "test": []}

    train_r, val_r, test_r = ratios
    total_r = train_r + val_r + test_r
    val_frac = val_r / total_r
    test_frac = test_r / total_r

    n_val = max(1, int(round(n * val_frac)))
    n_test = max(1, int(round(n * test_frac)))
    if n_val + n_test >= n:
        n_val = 1
        n_test = 1
    n_train = n - n_val - n_test

    return {
        "train": shuffled[:n_train],
        "val": shuffled[n_train : n_train + n_val],
        "test": shuffled[n_train + n_val :],
    }


def _write_sample(
    output_dir: Path,
    split: str,
    stem: str,
    image_bytes: bytes,
    image_suffix: str,
    label_lines: list[str],
    class_ids: list[int],
    source_bucket: str,
    seen_hashes: dict[str, str],
    counters: BuildCounters,
    source_sha256: str | None = None,
) -> bool:
    """Write one deduplicated (image, label) sample into ``output_dir`` and update counters."""
    out_sha = sha256_bytes(image_bytes)
    if out_sha in seen_hashes or (source_sha256 is not None and source_sha256 in seen_hashes):
        counters.skipped_duplicates += 1
        return False

    seen_hashes[out_sha] = split
    if source_sha256 is not None:
        seen_hashes[source_sha256] = split

    img_dir = output_dir / "images" / split
    lbl_dir = output_dir / "labels" / split
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    # Guarantee unique filename stem within split
    safe_stem = "".join(ch if (ch.isalnum() or ch in ("_", "-")) else "_" for ch in stem).strip("_")
    if not safe_stem:
        safe_stem = out_sha[:12]
    candidate_img = img_dir / f"{safe_stem}{image_suffix}"
    candidate_lbl = lbl_dir / f"{safe_stem}.txt"
    if candidate_img.exists() or candidate_lbl.exists():
        safe_stem = f"{safe_stem}_{out_sha[:8]}"
        candidate_img = img_dir / f"{safe_stem}{image_suffix}"
        candidate_lbl = lbl_dir / f"{safe_stem}.txt"

    candidate_img.write_bytes(image_bytes)
    label_content = ("\n".join(label_lines) + "\n") if label_lines else ""
    candidate_lbl.write_text(label_content, encoding="utf-8")

    counters.split_hashes[split].add(out_sha)
    counters.split_images[split] += 1
    counters.source_buckets[source_bucket] += 1
    counters.split_source_buckets[split][source_bucket] += 1

    if label_lines:
        counters.split_positives[split] += 1
        seen_cls_in_img: set[int] = set()
        for cid in class_ids:
            cname = V2_CLASS_NAMES.get(cid)
            if cname is None:
                continue
            counters.split_class_instances[split][cname] += 1
            seen_cls_in_img.add(cid)
        for cid in seen_cls_in_img:
            cname = V2_CLASS_NAMES.get(cid)
            if cname is not None:
                counters.split_class_images[split][cname] += 1
    else:
        counters.split_negatives[split] += 1

    return True


def ingest_base_dataset(
    base_dir: Path,
    output_dir: Path,
    seen_hashes: dict[str, str],
    counters: BuildCounters,
) -> int:
    """Remap an existing YOLO dataset (e.g. ``ml/prepared_dataset``) while preserving splits."""
    base_dir = base_dir.resolve()
    if not base_dir.is_dir():
        raise FileNotFoundError(f"Base dataset directory not found: {base_dir}")

    class_remap = load_base_class_remap(base_dir)
    logger.info("Ingesting base dataset %s with class remap %s", base_dir, class_remap)

    written = 0
    for split in SPLITS:
        img_dir = base_dir / "images" / split
        lbl_dir = base_dir / "labels" / split
        if not img_dir.is_dir():
            continue

        images = sorted(
            p for p in img_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        for img_path in images:
            rel_parent = img_path.parent.relative_to(img_dir)
            lbl_path = lbl_dir / rel_parent / f"{img_path.stem}.txt"
            if not lbl_path.is_file():
                # Fallback to flat labels/<split>/<stem>.txt
                lbl_path = lbl_dir / f"{img_path.stem}.txt"
            if not lbl_path.is_file():
                counters.skipped_missing_labels += 1
                continue

            raw_label = lbl_path.read_text(encoding="utf-8", errors="replace")
            has_nonempty_input = bool(raw_label.strip())
            remapped_lines, class_ids, skipped_lines = remap_yolo_label_lines(
                raw_label, class_remap=class_remap
            )
            counters.skipped_invalid_label_lines += skipped_lines

            # Do not silently turn a positive image with all-dropped/corrupt boxes into a negative
            if has_nonempty_input and not remapped_lines:
                continue

            try:
                src_sha = sha256_file(img_path)
                out_bytes, out_suffix, was_alpha = prepare_image_bytes(img_path)
            except Exception as exc:
                logger.warning("Skipping corrupt base image %s: %s", img_path, exc)
                counters.skipped_corrupt_images += 1
                continue

            if was_alpha:
                counters.alpha_composited_images += 1

            bucket = "base_positive" if remapped_lines else "base_negative"
            stem = f"base_{img_path.stem}"
            if _write_sample(
                output_dir=output_dir,
                split=split,
                stem=stem,
                image_bytes=out_bytes,
                image_suffix=out_suffix,
                label_lines=remapped_lines,
                class_ids=class_ids,
                source_bucket=bucket,
                seen_hashes=seen_hashes,
                counters=counters,
                source_sha256=src_sha,
            ):
                written += 1

    logger.info("Ingested %d images from base dataset %s", written, base_dir)
    return written


def _locate_label_for_image(img_path: Path, root_dir: Path) -> Path | None:
    """Locate a YOLO ``.txt`` label for an image in standard or flat YOLO directory layouts."""
    sibling = img_path.with_suffix(".txt")
    if sibling.is_file():
        return sibling

    parts = list(img_path.relative_to(root_dir).parts)
    if "images" in parts:
        idx = parts.index("images")
        mirrored = root_dir.joinpath(*parts[:idx], "labels", *parts[idx + 1 :]).with_suffix(".txt")
        if mirrored.is_file():
            return mirrored

    flat_labels = root_dir / "labels" / f"{img_path.stem}.txt"
    if flat_labels.is_file():
        return flat_labels

    return None


def ingest_long_gun_dataset(
    long_gun_dir: Path,
    output_dir: Path,
    seen_hashes: dict[str, str],
    counters: BuildCounters,
    seed: int = 42,
) -> int:
    """Ingest a YOLO-formatted ``long_gun`` folder, remapping all boxes to class ``1: long_gun``."""
    long_gun_dir = long_gun_dir.resolve()
    if not long_gun_dir.is_dir():
        raise FileNotFoundError(f"Long-gun dataset directory not found: {long_gun_dir}")

    presplit = any((long_gun_dir / "images" / s).is_dir() for s in SPLITS)
    written = 0

    if presplit:
        logger.info("Ingesting pre-split long_gun dataset from %s", long_gun_dir)
        for split in SPLITS:
            img_dir = long_gun_dir / "images" / split
            lbl_dir = long_gun_dir / "labels" / split
            if not img_dir.is_dir():
                continue
            images = sorted(
                p
                for p in img_dir.rglob("*")
                if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
            )
            for img_path in images:
                rel_parent = img_path.parent.relative_to(img_dir)
                lbl_path = lbl_dir / rel_parent / f"{img_path.stem}.txt"
                if not lbl_path.is_file():
                    lbl_path = lbl_dir / f"{img_path.stem}.txt"
                if not lbl_path.is_file():
                    counters.skipped_missing_labels += 1
                    continue
                written += _ingest_single_long_gun(
                    img_path=img_path,
                    lbl_path=lbl_path,
                    split=split,
                    output_dir=output_dir,
                    seen_hashes=seen_hashes,
                    counters=counters,
                )
    else:
        logger.info(
            "Ingesting unsplit long_gun folder %s with deterministic 70/15/15 splitting",
            long_gun_dir,
        )
        candidates: list[tuple[Path, Path]] = []
        all_images = sorted(
            p
            for p in long_gun_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        # Deduplicate by source SHA-256 BEFORE splitting so duplicates cannot straddle splits
        local_seen: set[str] = set()
        for img_path in all_images:
            lbl_path = _locate_label_for_image(img_path, long_gun_dir)
            if lbl_path is None:
                counters.skipped_missing_labels += 1
                continue
            src_sha = sha256_file(img_path)
            if src_sha in local_seen or src_sha in seen_hashes:
                counters.skipped_duplicates += 1
                continue
            local_seen.add(src_sha)
            candidates.append((img_path, lbl_path))

        split_map = assign_deterministic_splits(candidates, seed=seed + 101)
        for split in SPLITS:
            for img_path, lbl_path in split_map[split]:
                written += _ingest_single_long_gun(
                    img_path=img_path,
                    lbl_path=lbl_path,
                    split=split,
                    output_dir=output_dir,
                    seen_hashes=seen_hashes,
                    counters=counters,
                )

    logger.info("Ingested %d long_gun images from %s", written, long_gun_dir)
    return written


def _ingest_single_long_gun(
    img_path: Path,
    lbl_path: Path,
    split: str,
    output_dir: Path,
    seen_hashes: dict[str, str],
    counters: BuildCounters,
) -> int:
    raw_label = lbl_path.read_text(encoding="utf-8", errors="replace")
    remapped_lines, class_ids, skipped_lines = remap_yolo_label_lines(
        raw_label, force_class_id=1
    )
    counters.skipped_invalid_label_lines += skipped_lines
    if not remapped_lines:
        return 0

    try:
        src_sha = sha256_file(img_path)
        out_bytes, out_suffix, was_alpha = prepare_image_bytes(img_path)
    except Exception as exc:
        logger.warning("Skipping corrupt long_gun image %s: %s", img_path, exc)
        counters.skipped_corrupt_images += 1
        return 0

    if was_alpha:
        counters.alpha_composited_images += 1

    ok = _write_sample(
        output_dir=output_dir,
        split=split,
        stem=f"longgun_{img_path.stem}",
        image_bytes=out_bytes,
        image_suffix=out_suffix,
        label_lines=remapped_lines,
        class_ids=class_ids,
        source_bucket="long_gun",
        seen_hashes=seen_hashes,
        counters=counters,
        source_sha256=src_sha,
    )
    return 1 if ok else 0


# ---------------------------------------------------------------------------
# COCO val2017 Hard-Negative Selection & Download
# ---------------------------------------------------------------------------


def select_coco_hard_negatives(
    instances_json_path: Path,
    limit: int = 3000,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Select real-world hard negatives from COCO ``instances_val2017.json``.

    Rules:
    - Strictly excludes ANY image containing COCO category ``knife`` (id 49 or name ``knife``),
      even if the image also contains handheld confusers.
    - Prioritizes images containing handheld confuser objects (``cell phone``, ``remote``,
      ``hair drier``, ``bottle``, ``fork``, ``spoon``, ``scissors``, ``umbrella``,
      ``handbag``, ``baseball bat``) before filling remaining quota with diverse clean scenes.
    """
    payload = json.loads(Path(instances_json_path).read_text(encoding="utf-8"))
    categories = payload.get("categories", [])
    images = payload.get("images", [])
    annotations = payload.get("annotations", [])

    id_to_name: dict[int, str] = {}
    excluded_cat_ids: set[int] = set(COCO_EXCLUDED_CATEGORY_IDS)
    confuser_cat_ids: set[int] = set()

    for cat in categories:
        cid = int(cat["id"])
        cname = str(cat.get("name", "")).strip().lower()
        id_to_name[cid] = cname
        if cname in COCO_EXCLUDED_CATEGORY_NAMES:
            excluded_cat_ids.add(cid)
        if cname in COCO_HANDHELD_CONFUSER_NAMES:
            confuser_cat_ids.add(cid)

    excluded_image_ids: set[int] = set()
    confuser_hits_by_image: dict[int, Counter[str]] = defaultdict(Counter)

    for ann in annotations:
        img_id = int(ann["image_id"])
        cid = int(ann["category_id"])
        if cid in excluded_cat_ids:
            excluded_image_ids.add(img_id)
        elif cid in confuser_cat_ids:
            confuser_hits_by_image[img_id][id_to_name.get(cid, str(cid))] += 1

    confuser_records: list[dict[str, Any]] = []
    scene_records: list[dict[str, Any]] = []

    for img in sorted(images, key=lambda item: int(item["id"])):
        img_id = int(img["id"])
        if img_id in excluded_image_ids:
            continue
        file_name = str(img["file_name"])
        hits = confuser_hits_by_image.get(img_id)
        if hits:
            confuser_records.append(
                {
                    "id": img_id,
                    "file_name": file_name,
                    "bucket": "coco_handheld_confuser",
                    "confusers": sorted(hits.keys()),
                    "confuser_box_count": int(sum(hits.values())),
                }
            )
        else:
            scene_records.append(
                {
                    "id": img_id,
                    "file_name": file_name,
                    "bucket": "coco_scene",
                    "confusers": [],
                    "confuser_box_count": 0,
                }
            )

    # Deterministically shuffle within priority tiers so rich multi-confuser images rank first
    rng_conf = random.Random(seed)
    rng_conf.shuffle(confuser_records)
    confuser_records.sort(
        key=lambda rec: (-len(rec["confusers"]), -rec["confuser_box_count"])
    )

    rng_scene = random.Random(seed + 1)
    rng_scene.shuffle(scene_records)

    effective_limit = max(0, int(limit))
    selected = (confuser_records + scene_records)[:effective_limit]
    selected_confusers = sum(1 for r in selected if r["bucket"] == "coco_handheld_confuser")
    selected_scenes = sum(1 for r in selected if r["bucket"] == "coco_scene")

    stats = {
        "total_coco_images": len(images),
        "excluded_knife_images": len(excluded_image_ids),
        "available_handheld_confuser_images": len(confuser_records),
        "available_scene_images": len(scene_records),
        "requested_limit": effective_limit,
        "selected_total": len(selected),
        "selected_handheld_confusers": selected_confusers,
        "selected_scenes": selected_scenes,
    }
    return selected, stats


def _download_with_cache(url: str, dest_path: Path) -> Path:
    """Download ``url`` to ``dest_path`` atomically if not already cached."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    if dest_path.is_file() and dest_path.stat().st_size > 0:
        logger.info("Using cached download: %s", dest_path)
        return dest_path

    tmp_path = dest_path.with_suffix(dest_path.suffix + ".part")
    logger.info("Downloading %s -> %s", url, dest_path)
    req = urllib.request.Request(url, headers={"User-Agent": "ForensicVisionDatasetBuilder/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, tmp_path.open("wb") as out_fh:
        total = int(resp.headers.get("Content-Length") or 0)
        downloaded = 0
        next_log_mb = 50
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            out_fh.write(chunk)
            downloaded += len(chunk)
            downloaded_mb = downloaded // (1024 * 1024)
            if downloaded_mb >= next_log_mb:
                if total > 0:
                    pct = 100.0 * downloaded / total
                    logger.info(
                        "  %s: %d MB / %d MB (%.1f%%)",
                        dest_path.name,
                        downloaded_mb,
                        total // (1024 * 1024),
                        pct,
                    )
                else:
                    logger.info("  %s: %d MB downloaded", dest_path.name, downloaded_mb)
                next_log_mb += 50
    tmp_path.replace(dest_path)
    return dest_path


def download_coco_val2017(cache_dir: Path) -> tuple[Path, Path]:
    """Download and extract COCO ``val2017`` images and ``instances_val2017.json`` into cache."""
    cache_dir = cache_dir.resolve()
    coco_root = cache_dir / "coco2017"
    coco_root.mkdir(parents=True, exist_ok=True)

    images_dir = coco_root / "val2017"
    instances_json = coco_root / "annotations" / "instances_val2017.json"

    if not instances_json.is_file():
        ann_zip = _download_with_cache(
            COCO_ANNOTATIONS_URL, coco_root / "annotations_trainval2017.zip"
        )
        logger.info("Extracting instances_val2017.json from %s", ann_zip)
        with zipfile.ZipFile(ann_zip, "r") as zf:
            member_name = "annotations/instances_val2017.json"
            if member_name not in zf.namelist():
                raise FileNotFoundError(
                    f"Expected {member_name} inside {ann_zip}"
                )
            instances_json.parent.mkdir(parents=True, exist_ok=True)
            instances_json.write_bytes(zf.read(member_name))

    if not images_dir.is_dir() or not any(images_dir.glob("*.jpg")):
        img_zip = _download_with_cache(COCO_VAL2017_IMAGES_URL, coco_root / "val2017.zip")
        logger.info("Extracting COCO val2017 images from %s", img_zip)
        with zipfile.ZipFile(img_zip, "r") as zf:
            zf.extractall(coco_root)

    return images_dir, instances_json


def ingest_coco_hard_negatives(
    coco_images_dir: Path,
    instances_json_path: Path,
    output_dir: Path,
    seen_hashes: dict[str, str],
    counters: BuildCounters,
    limit: int = 3000,
    seed: int = 42,
) -> int:
    """Ingest selected non-knife COCO val2017 hard negatives with empty YOLO labels."""
    selected, stats = select_coco_hard_negatives(
        instances_json_path=instances_json_path, limit=limit, seed=seed
    )
    counters.coco_stats = stats
    logger.info(
        "COCO val2017 selection: %d total (%d handheld confusers, %d clean scenes; "
        "%d knife images strictly excluded)",
        stats["selected_total"],
        stats["selected_handheld_confusers"],
        stats["selected_scenes"],
        stats["excluded_knife_images"],
    )

    confusers = [r for r in selected if r["bucket"] == "coco_handheld_confuser"]
    scenes = [r for r in selected if r["bucket"] == "coco_scene"]

    conf_splits = assign_deterministic_splits(confusers, seed=seed + 201)
    scene_splits = assign_deterministic_splits(scenes, seed=seed + 202)

    written = 0
    for split in SPLITS:
        for rec in conf_splits[split] + scene_splits[split]:
            img_path = coco_images_dir / rec["file_name"]
            if not img_path.is_file():
                continue
            try:
                src_sha = sha256_file(img_path)
                out_bytes, out_suffix, was_alpha = prepare_image_bytes(img_path)
            except Exception as exc:
                logger.warning("Skipping corrupt COCO image %s: %s", img_path, exc)
                counters.skipped_corrupt_images += 1
                continue

            if was_alpha:
                counters.alpha_composited_images += 1

            prefix = "coco_conf" if rec["bucket"] == "coco_handheld_confuser" else "coco_scene"
            if _write_sample(
                output_dir=output_dir,
                split=split,
                stem=f"{prefix}_{img_path.stem}",
                image_bytes=out_bytes,
                image_suffix=out_suffix,
                label_lines=[],
                class_ids=[],
                source_bucket=rec["bucket"],
                seen_hashes=seen_hashes,
                counters=counters,
                source_sha256=src_sha,
            ):
                written += 1

    logger.info("Ingested %d COCO hard-negative images", written)
    return written


# ---------------------------------------------------------------------------
# Programmatic Flat-Icon & Graphic Hard Negatives (Pillow + NumPy Only)
# ---------------------------------------------------------------------------


def _pick_synthetic_background(rng: random.Random) -> tuple[str, tuple[int, int, int]]:
    """Sample background bucket matching production neutral-gray alpha composite + slide themes."""
    r = rng.random()
    if r < 0.40:
        return "neutral_gray", ALPHA_COMPOSITE_BG_RGB
    if r < 0.65:
        return "white", (255, 255, 255)
    if r < 0.85:
        return "dark_mode", rng.choice(_DARK_MODE_BGS)
    return "colored", rng.choice(_COLORED_SLIDE_BGS)


def _pick_fg_colors(
    bg_rgb: tuple[int, int, int], rng: random.Random
) -> tuple[tuple[int, int, int, int], tuple[int, int, int, int]]:
    luma = 0.299 * bg_rgb[0] + 0.587 * bg_rgb[1] + 0.114 * bg_rgb[2]
    palette = _ICON_FG_LIGHT_BG_COLORS if luma >= 120 else _ICON_FG_DARK_BG_COLORS
    primary = rng.choice(palette)
    accent = rng.choice(palette)
    while accent == primary and len(palette) > 1:
        accent = rng.choice(palette)
    alpha = rng.randint(220, 255)
    return (*primary, alpha), (*accent, rng.randint(190, 255))


def _draw_synthetic_icon_rgba(
    width: int,
    height: int,
    kind: str,
    primary: tuple[int, int, int, int],
    accent: tuple[int, int, int, int],
    rng: random.Random,
) -> Image.Image:
    """Render a procedural flat icon or diagram onto a transparent RGBA canvas."""
    canvas = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas)

    min_dim = min(width, height)
    pad = int(min_dim * rng.uniform(0.12, 0.24))
    cx, cy = width / 2.0, height / 2.0
    x0, y0 = pad, pad
    x1, y1 = width - pad, height - pad
    stroke = max(2, int(min_dim * rng.uniform(0.03, 0.065)))

    if kind == "battery":
        vertical = rng.random() < 0.35
        levels = rng.randint(1, 4)
        if vertical:
            bw = int((x1 - x0) * 0.55)
            bx0, bx1 = int(cx - bw / 2), int(cx + bw / 2)
            by0 = int(y0 + min_dim * 0.08)
            by1 = y1
            nub_w = int(bw * 0.42)
            draw.rounded_rectangle(
                [int(cx - nub_w / 2), y0, int(cx + nub_w / 2), by0 + stroke],
                radius=max(2, stroke // 2),
                fill=primary,
            )
            draw.rounded_rectangle(
                [bx0, by0, bx1, by1],
                radius=max(4, stroke),
                outline=primary,
                width=stroke,
            )
            inner_pad = stroke * 2
            seg_h = max(4, (by1 - by0 - inner_pad * 2) // 4)
            for i in range(levels):
                sy1 = by1 - inner_pad - i * seg_h
                sy0 = max(by0 + inner_pad, sy1 - int(seg_h * 0.72))
                draw.rectangle([bx0 + inner_pad, sy0, bx1 - inner_pad, sy1], fill=accent)
        else:
            bh = int((y1 - y0) * 0.52)
            by0, by1 = int(cy - bh / 2), int(cy + bh / 2)
            bx0 = x0
            bx1 = int(x1 - min_dim * 0.08)
            nub_h = int(bh * 0.42)
            draw.rounded_rectangle(
                [bx1 - stroke, int(cy - nub_h / 2), x1, int(cy + nub_h / 2)],
                radius=max(2, stroke // 2),
                fill=primary,
            )
            draw.rounded_rectangle(
                [bx0, by0, bx1, by1],
                radius=max(4, stroke),
                outline=primary,
                width=stroke,
            )
            inner_pad = stroke * 2
            seg_w = max(4, (bx1 - bx0 - inner_pad * 2) // 4)
            for i in range(levels):
                sx0 = bx0 + inner_pad + i * seg_w
                sx1 = min(bx1 - inner_pad, sx0 + int(seg_w * 0.72))
                draw.rectangle([sx0, by0 + inner_pad, sx1, by1 - inner_pad], fill=accent)

    elif kind == "chevron":
        count = rng.randint(1, 3)
        direction = rng.choice(["right", "left", "up", "down"])
        span = min_dim * 0.24
        step = min_dim * 0.14
        for idx in range(count):
            offset = (idx - (count - 1) / 2.0) * step
            col = primary if idx % 2 == 0 else accent
            if direction == "right":
                pts = [
                    (cx + offset - span * 0.5, cy - span),
                    (cx + offset + span * 0.5, cy),
                    (cx + offset - span * 0.5, cy + span),
                ]
            elif direction == "left":
                pts = [
                    (cx + offset + span * 0.5, cy - span),
                    (cx + offset - span * 0.5, cy),
                    (cx + offset + span * 0.5, cy + span),
                ]
            elif direction == "up":
                pts = [
                    (cx - span, cy + offset + span * 0.5),
                    (cx, cy + offset - span * 0.5),
                    (cx + span, cy + offset + span * 0.5),
                ]
            else:
                pts = [
                    (cx - span, cy + offset - span * 0.5),
                    (cx, cy + offset + span * 0.5),
                    (cx + span, cy + offset - span * 0.5),
                ]
            draw.line(pts, fill=col, width=stroke + 2, joint="curve")

    elif kind == "compass":
        radius = (min(x1 - x0, y1 - y0)) / 2.0
        draw.ellipse(
            [cx - radius, cy - radius, cx + radius, cy + radius],
            outline=primary,
            width=stroke,
        )
        for deg in (0, 90, 180, 270):
            rad = math.radians(deg)
            tx0 = cx + math.cos(rad) * radius * 0.78
            ty0 = cy + math.sin(rad) * radius * 0.78
            tx1 = cx + math.cos(rad) * radius * 0.96
            ty1 = cy + math.sin(rad) * radius * 0.96
            draw.line([(tx0, ty0), (tx1, ty1)], fill=primary, width=max(2, stroke // 2))

        angle = rng.uniform(0, 2 * math.pi)
        tip = radius * 0.68
        side = radius * 0.20
        p_n = (cx + math.cos(angle) * tip, cy + math.sin(angle) * tip)
        p_s = (cx - math.cos(angle) * tip, cy - math.sin(angle) * tip)
        p_e = (cx - math.sin(angle) * side, cy + math.cos(angle) * side)
        p_w = (cx + math.sin(angle) * side, cy - math.cos(angle) * side)
        draw.polygon([p_n, p_e, p_w], fill=accent)
        draw.polygon([p_s, p_e, p_w], fill=primary)
        r_dot = max(3, stroke // 2)
        draw.ellipse([cx - r_dot, cy - r_dot, cx + r_dot, cy + r_dot], fill=(255, 255, 255, 255))

    elif kind == "arrow":
        angle = rng.uniform(0, 2 * math.pi)
        length = min_dim * rng.uniform(0.28, 0.36)
        dx, dy = math.cos(angle), math.sin(angle)
        px, py = -dy, dx
        tail = (cx - dx * length, cy - dy * length)
        head = (cx + dx * length, cy + dy * length)
        neck = (cx + dx * length * 0.25, cy + dy * length * 0.25)
        hw = min_dim * rng.uniform(0.14, 0.22)
        sw = max(3.0, min_dim * rng.uniform(0.04, 0.08))
        poly = [
            (tail[0] + px * sw, tail[1] + py * sw),
            (neck[0] + px * sw, neck[1] + py * sw),
            (neck[0] + px * hw, neck[1] + py * hw),
            head,
            (neck[0] - px * hw, neck[1] - py * hw),
            (neck[0] - px * sw, neck[1] - py * sw),
            (tail[0] - px * sw, tail[1] - py * sw),
        ]
        if rng.random() < 0.7:
            draw.polygon(poly, fill=primary, outline=accent)
        else:
            draw.polygon(poly, outline=primary)
            draw.line(poly + [poly[0]], fill=primary, width=max(2, stroke // 2))

    elif kind == "checkmark":
        radius = min(x1 - x0, y1 - y0) / 2.0
        if rng.random() < 0.55:
            draw.ellipse(
                [cx - radius, cy - radius, cx + radius, cy + radius],
                fill=(*primary[:3], 45),
                outline=primary,
                width=stroke,
            )
        else:
            draw.rounded_rectangle(
                [cx - radius, cy - radius, cx + radius, cy + radius],
                radius=int(radius * 0.25),
                outline=primary,
                width=stroke,
            )
        if rng.random() < 0.75:
            pts = [
                (cx - radius * 0.42, cy + radius * 0.04),
                (cx - radius * 0.10, cy + radius * 0.36),
                (cx + radius * 0.46, cy - radius * 0.30),
            ]
            draw.line(pts, fill=accent, width=stroke + 3, joint="curve")
        else:
            d = radius * 0.36
            draw.line([(cx - d, cy - d), (cx + d, cy + d)], fill=accent, width=stroke + 2)
            draw.line([(cx - d, cy + d), (cx + d, cy - d)], fill=accent, width=stroke + 2)

    elif kind == "ui_badge":
        variant = rng.choice(["shield", "toggle", "magnifier", "pill_bars"])
        radius = min(x1 - x0, y1 - y0) / 2.0
        if variant == "shield":
            pts = [
                (cx, cy - radius * 0.9),
                (cx + radius * 0.82, cy - radius * 0.55),
                (cx + radius * 0.68, cy + radius * 0.28),
                (cx, cy + radius * 0.92),
                (cx - radius * 0.68, cy + radius * 0.28),
                (cx - radius * 0.82, cy - radius * 0.55),
            ]
            draw.polygon(pts, fill=(*primary[:3], 60), outline=primary)
            draw.line(pts + [pts[0]], fill=primary, width=stroke)
            draw.ellipse(
                [cx - radius * 0.22, cy - radius * 0.22, cx + radius * 0.22, cy + radius * 0.22],
                fill=accent,
            )
        elif variant == "toggle":
            th = radius * 0.78
            tw = radius * 1.55
            draw.rounded_rectangle(
                [cx - tw / 2, cy - th / 2, cx + tw / 2, cy + th / 2],
                radius=int(th / 2),
                fill=primary,
            )
            kr = th * 0.36
            kx = cx + (tw * 0.24 if rng.random() < 0.5 else -tw * 0.24)
            draw.ellipse([kx - kr, cy - kr, kx + kr, cy + kr], fill=(255, 255, 255, 245))
        elif variant == "magnifier":
            lr = radius * 0.52
            lx, ly = cx - radius * 0.16, cy - radius * 0.16
            draw.ellipse(
                [lx - lr, ly - lr, lx + lr, ly + lr],
                outline=primary,
                width=stroke,
            )
            draw.line(
                [(lx + lr * 0.7, ly + lr * 0.7), (cx + radius * 0.8, cy + radius * 0.8)],
                fill=accent,
                width=stroke + 3,
            )
        else:
            # Horizontal UI badge / equalizer bars
            bar_count = rng.randint(3, 5)
            bar_w = max(6, int((x1 - x0) / (bar_count * 1.6)))
            gap = bar_w // 2
            total_w = bar_count * bar_w + (bar_count - 1) * gap
            sx = int(cx - total_w / 2)
            for i in range(bar_count):
                bh = int((y1 - y0) * rng.uniform(0.25, 0.88))
                bx = sx + i * (bar_w + gap)
                draw.rounded_rectangle(
                    [bx, y1 - bh, bx + bar_w, y1],
                    radius=max(2, bar_w // 4),
                    fill=primary if i % 2 == 0 else accent,
                )

    elif kind == "geometric_diagram":
        sub = rng.choice(["flowchart", "hex_nodes", "rings"])
        if sub == "flowchart":
            bw = int((x1 - x0) * 0.42)
            bh = int((y1 - y0) * 0.24)
            top_box = [int(cx - bw / 2), y0, int(cx + bw / 2), y0 + bh]
            bl_box = [x0, y1 - bh, x0 + bw, y1]
            br_box = [x1 - bw, y1 - bh, x1, y1]
            draw.rounded_rectangle(top_box, radius=6, fill=(*primary[:3], 70), outline=primary, width=stroke)
            draw.rounded_rectangle(bl_box, radius=6, fill=(*accent[:3], 70), outline=accent, width=stroke)
            draw.rounded_rectangle(br_box, radius=6, fill=(*accent[:3], 70), outline=accent, width=stroke)
            mid_y = int((top_box[3] + bl_box[1]) / 2)
            draw.line([(cx, top_box[3]), (cx, mid_y)], fill=primary, width=max(2, stroke // 2))
            draw.line(
                [(x0 + bw / 2, mid_y), (x1 - bw / 2, mid_y)],
                fill=primary,
                width=max(2, stroke // 2),
            )
            draw.line([(x0 + bw / 2, mid_y), (x0 + bw / 2, bl_box[1])], fill=primary, width=max(2, stroke // 2))
            draw.line([(x1 - bw / 2, mid_y), (x1 - bw / 2, br_box[1])], fill=primary, width=max(2, stroke // 2))
        elif sub == "hex_nodes":
            radius = min(x1 - x0, y1 - y0) * 0.44
            sides = rng.choice([5, 6, 8])
            rot = rng.uniform(0, math.pi)
            pts = [
                (
                    cx + math.cos(rot + 2 * math.pi * k / sides) * radius,
                    cy + math.sin(rot + 2 * math.pi * k / sides) * radius,
                )
                for k in range(sides)
            ]
            draw.polygon(pts, fill=(*primary[:3], 50), outline=primary)
            draw.line(pts + [pts[0]], fill=primary, width=stroke)
            nr = max(3, stroke)
            for px, py in pts:
                draw.ellipse([px - nr, py - nr, px + nr, py + nr], fill=accent)
        else:
            max_r = min(x1 - x0, y1 - y0) / 2.0
            for frac, col in ((0.95, primary), (0.65, accent), (0.35, primary)):
                rr = max_r * frac
                draw.ellipse(
                    [cx - rr, cy - rr, cx + rr, cy + rr],
                    outline=col,
                    width=max(2, stroke - 1),
                )

    else:  # robot_device (robot head, chip, sensor radar, wheeled bot)
        sub = rng.choice(["robot_head", "microchip", "radar_waves"])
        radius = min(x1 - x0, y1 - y0) * 0.44
        if sub == "robot_head":
            hx0, hy0 = int(cx - radius * 0.85), int(cy - radius * 0.55)
            hx1, hy1 = int(cx + radius * 0.85), int(cy + radius * 0.80)
            draw.rounded_rectangle(
                [hx0, hy0, hx1, hy1],
                radius=max(6, int(radius * 0.28)),
                fill=(*primary[:3], 65),
                outline=primary,
                width=stroke,
            )
            # Antenna
            draw.line([(cx, hy0), (cx, int(hy0 - radius * 0.35))], fill=primary, width=stroke)
            ar = max(4, stroke)
            draw.ellipse(
                [cx - ar, hy0 - radius * 0.35 - ar, cx + ar, hy0 - radius * 0.35 + ar],
                fill=accent,
            )
            # Eyes + visor mouth
            er = max(4, int(radius * 0.16))
            ey = int(cy - radius * 0.05)
            draw.ellipse([cx - radius * 0.36 - er, ey - er, cx - radius * 0.36 + er, ey + er], fill=accent)
            draw.ellipse([cx + radius * 0.36 - er, ey - er, cx + radius * 0.36 + er, ey + er], fill=accent)
            draw.rounded_rectangle(
                [int(cx - radius * 0.42), int(cy + radius * 0.32), int(cx + radius * 0.42), int(cy + radius * 0.50)],
                radius=3,
                fill=primary,
            )
        elif sub == "microchip":
            cr = radius * 0.58
            draw.rounded_rectangle(
                [cx - cr, cy - cr, cx + cr, cy + cr],
                radius=max(4, stroke),
                fill=(*primary[:3], 55),
                outline=primary,
                width=stroke,
            )
            pin_len = radius * 0.32
            for frac in (-0.55, 0.0, 0.55):
                off = cr * frac
                draw.line([(cx + off, cy - cr), (cx + off, cy - cr - pin_len)], fill=accent, width=max(2, stroke // 2))
                draw.line([(cx + off, cy + cr), (cx + off, cy + cr + pin_len)], fill=accent, width=max(2, stroke // 2))
                draw.line([(cx - cr, cy + off), (cx - cr - pin_len, cy + off)], fill=accent, width=max(2, stroke // 2))
                draw.line([(cx + cr, cy + off), (cx + cr + pin_len, cy + off)], fill=accent, width=max(2, stroke // 2))
            ir = cr * 0.42
            draw.rectangle([cx - ir, cy - ir, cx + ir, cy + ir], fill=accent)
        else:
            # Sensor / ultrasonic wave arcs + emitter node (common in robotics slides)
            base_y = cy + radius * 0.55
            er = max(5, int(radius * 0.16))
            draw.ellipse([cx - er, base_y - er, cx + er, base_y + er], fill=accent)
            for frac in (0.45, 0.85, 1.25):
                rr = radius * frac
                draw.arc(
                    [cx - rr, base_y - rr, cx + rr, base_y + rr],
                    start=215,
                    end=325,
                    fill=primary,
                    width=stroke,
                )

    return canvas


def render_synthetic_icon_rgb(
    rng: random.Random,
) -> tuple[Image.Image, str, str]:
    """Generate one synthetic flat-icon RGB image and return ``(rgb_image, kind, bg_bucket)``."""
    if rng.random() < 0.70:
        width, height = rng.choice(_PRESET_ICON_SIZES)
    else:
        width = rng.randint(128, 640)
        height = rng.randint(128, 640)

    kind = rng.choice(_SYNTHETIC_ICON_KINDS)
    bg_bucket, bg_rgb = _pick_synthetic_background(rng)
    primary, accent = _pick_fg_colors(bg_rgb, rng)

    fg_rgba = _draw_synthetic_icon_rgba(
        width=width,
        height=height,
        kind=kind,
        primary=primary,
        accent=accent,
        rng=rng,
    )

    # Optional subtle synthetic texture noise on ~15% of colored/dark backgrounds
    bg_rgba = Image.new("RGBA", (width, height), (*bg_rgb, 255))
    rgb_img = Image.alpha_composite(bg_rgba, fg_rgba).convert("RGB")
    if rng.random() < 0.15:
        arr = np.asarray(rgb_img, dtype=np.int16)
        noise_rng = np.random.default_rng(rng.randint(0, 2**31 - 1))
        noise = noise_rng.integers(-6, 7, size=arr.shape, dtype=np.int16)
        arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
        rgb_img = Image.fromarray(arr, mode="RGB")

    return rgb_img, kind, bg_bucket


def generate_synthetic_icon_negatives(
    count: int,
    output_dir: Path,
    seen_hashes: dict[str, str],
    counters: BuildCounters,
    seed: int = 42,
) -> int:
    """Procedurally generate ``count`` flat-icon / UI graphic hard negatives across splits."""
    count = max(0, int(count))
    if count == 0:
        return 0

    indices = list(range(count))
    split_indices = assign_deterministic_splits(indices, seed=seed + 301)

    written = 0
    for split in SPLITS:
        for idx in split_indices[split]:
            item_rng = random.Random((seed + 1) * 1_000_003 + idx)
            rgb_img, kind, bg_bucket = render_synthetic_icon_rgb(item_rng)

            buf = io.BytesIO()
            if item_rng.random() < 0.70:
                rgb_img.save(buf, format="PNG")
                suffix = ".png"
            else:
                rgb_img.save(buf, format="JPEG", quality=item_rng.randint(82, 95))
                suffix = ".jpg"

            if _write_sample(
                output_dir=output_dir,
                split=split,
                stem=f"synth_{kind}_{idx:05d}",
                image_bytes=buf.getvalue(),
                image_suffix=suffix,
                label_lines=[],
                class_ids=[],
                source_bucket="synthetic_icon",
                seen_hashes=seen_hashes,
                counters=counters,
            ):
                written += 1
                counters.synthetic_bg_counts[bg_bucket] += 1
                counters.synthetic_kind_counts[kind] += 1

    logger.info("Generated %d synthetic flat-icon hard negatives", written)
    return written


def ingest_extra_negatives(
    extra_dir: Path,
    output_dir: Path,
    seen_hashes: dict[str, str],
    counters: BuildCounters,
    seed: int = 42,
) -> int:
    """Fold in an extra local folder of non-weapon images as empty-label hard negatives."""
    extra_dir = extra_dir.resolve()
    if not extra_dir.is_dir():
        raise FileNotFoundError(f"Extra negatives directory not found: {extra_dir}")

    warning_msg = (
        "Ensure --extra-negatives-dir does NOT contain holdout evaluation files "
        "(e.g., demo_images or held-out test slides) to prevent evaluation leakage."
    )
    logger.warning("[REMINDER] %s (source=%s)", warning_msg, extra_dir)
    counters.notes.append(warning_msg)

    all_images = sorted(
        p for p in extra_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    unique_paths: list[Path] = []
    local_seen: set[str] = set()
    for p in all_images:
        src_sha = sha256_file(p)
        if src_sha in local_seen or src_sha in seen_hashes:
            counters.skipped_duplicates += 1
            continue
        local_seen.add(src_sha)
        unique_paths.append(p)

    split_map = assign_deterministic_splits(unique_paths, seed=seed + 401)
    written = 0
    for split in SPLITS:
        for img_path in split_map[split]:
            try:
                src_sha = sha256_file(img_path)
                out_bytes, out_suffix, was_alpha = prepare_image_bytes(img_path)
            except Exception as exc:
                logger.warning("Skipping corrupt extra negative %s: %s", img_path, exc)
                counters.skipped_corrupt_images += 1
                continue

            if was_alpha:
                counters.alpha_composited_images += 1

            if _write_sample(
                output_dir=output_dir,
                split=split,
                stem=f"extra_neg_{img_path.stem}",
                image_bytes=out_bytes,
                image_suffix=out_suffix,
                label_lines=[],
                class_ids=[],
                source_bucket="extra_negative",
                seen_hashes=seen_hashes,
                counters=counters,
                source_sha256=src_sha,
            ):
                written += 1

    logger.info("Ingested %d extra local hard negatives from %s", written, extra_dir)
    return written


def write_data_yaml(output_dir: Path) -> Path:
    """Write ``data.yaml`` matching ``ml/dataset_spec.md`` Stage 1 v2 macro-classes."""
    yaml_path = output_dir / "data.yaml"
    content = (
        "path: .\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n\n"
        "names:\n"
        "  0: handgun\n"
        "  1: long_gun\n"
        "  2: bladed_weapon\n"
    )
    yaml_path.write_text(content, encoding="utf-8")
    return yaml_path


def create_dataset_zip(output_dir: Path, zip_output: Path) -> Path:
    """Archive ``output_dir`` cleanly with relative paths from the dataset root."""
    zip_output = zip_output.resolve()
    zip_output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_output, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in sorted(output_dir.rglob("*")):
            if file_path.is_file():
                arcname = file_path.relative_to(output_dir).as_posix()
                zf.write(file_path, arcname=arcname)
    logger.info(
        "Created dataset archive %s (%.2f MB)",
        zip_output,
        zip_output.stat().st_size / (1024 * 1024),
    )
    return zip_output


def prepare_v2_dataset(
    output_dir: Path,
    base_dataset: Path | None = None,
    long_gun_dir: Path | None = None,
    download_coco_val: bool = False,
    coco_images_dir: Path | None = None,
    coco_instances_json: Path | None = None,
    coco_limit: int = 3000,
    synthetic_icons: int = 1200,
    extra_negatives_dir: Path | None = None,
    cache_dir: Path | None = None,
    zip_output: Path | None = None,
    seed: int = 42,
    clean_output: bool = True,
) -> dict[str, Any]:
    """Assemble the complete Stage 1 v2 YOLO dataset and return ``dataset_summary``."""
    output_dir = output_dir.resolve()
    if clean_output and output_dir.exists():
        shutil.rmtree(output_dir)
    for split in SPLITS:
        (output_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (output_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    seen_hashes: dict[str, str] = {}
    counters = BuildCounters()

    # 1. Existing local positive/negative YOLO splits (preserving train/val/test boundaries)
    if base_dataset is not None:
        ingest_base_dataset(
            base_dir=base_dataset,
            output_dir=output_dir,
            seen_hashes=seen_hashes,
            counters=counters,
        )
    else:
        counters.notes.append("No --base-dataset specified; skipped v1 positive ingestion.")

    # 2. Optional pluggable long_gun YOLO dataset
    if long_gun_dir is not None:
        ingest_long_gun_dataset(
            long_gun_dir=long_gun_dir,
            output_dir=output_dir,
            seen_hashes=seen_hashes,
            counters=counters,
            seed=seed,
        )
    else:
        note = (
            "--long-gun-dir omitted: class 1 (long_gun) remains reserved in data.yaml "
            "with 0 boxes; proceeding cleanly with available classes and hard negatives."
        )
        logger.info("[INFO] %s", note)
        counters.notes.append(note)

    # 3. Real-world COCO val2017 hard negatives (excluding knife id 49)
    if coco_images_dir is not None and coco_instances_json is not None:
        ingest_coco_hard_negatives(
            coco_images_dir=coco_images_dir,
            instances_json_path=coco_instances_json,
            output_dir=output_dir,
            seen_hashes=seen_hashes,
            counters=counters,
            limit=coco_limit,
            seed=seed,
        )
    elif download_coco_val:
        resolved_cache = (cache_dir or (Path(__file__).resolve().parent / ".cache")).resolve()
        images_dir, instances_json = download_coco_val2017(resolved_cache)
        ingest_coco_hard_negatives(
            coco_images_dir=images_dir,
            instances_json_path=instances_json,
            output_dir=output_dir,
            seen_hashes=seen_hashes,
            counters=counters,
            limit=coco_limit,
            seed=seed,
        )

    # 4. Programmatic flat-icon & graphic hard negatives
    if synthetic_icons > 0:
        generate_synthetic_icon_negatives(
            count=synthetic_icons,
            output_dir=output_dir,
            seen_hashes=seen_hashes,
            counters=counters,
            seed=seed,
        )

    # 5. Optional extra local non-weapon folders
    if extra_negatives_dir is not None:
        ingest_extra_negatives(
            extra_dir=extra_negatives_dir,
            output_dir=output_dir,
            seen_hashes=seen_hashes,
            counters=counters,
            seed=seed,
        )

    # Verify zero SHA-256 overlap across train/val/test
    train_shas = counters.split_hashes["train"]
    val_shas = counters.split_hashes["val"]
    test_shas = counters.split_hashes["test"]
    overlap_tv = len(train_shas & val_shas)
    overlap_tt = len(train_shas & test_shas)
    overlap_vt = len(val_shas & test_shas)
    zero_leakage = overlap_tv == 0 and overlap_tt == 0 and overlap_vt == 0
    if not zero_leakage:
        raise RuntimeError(
            f"Split leakage detected! overlaps: train&val={overlap_tv}, "
            f"train&test={overlap_tt}, val&test={overlap_vt}"
        )

    data_yaml_path = write_data_yaml(output_dir)

    total_images = sum(counters.split_images.values())
    total_positives = sum(counters.split_positives.values())
    total_negatives = sum(counters.split_negatives.values())
    overall_class_instances = {
        cname: sum(counters.split_class_instances[s][cname] for s in SPLITS)
        for cname in V2_CLASS_NAMES.values()
    }
    overall_class_images = {
        cname: sum(counters.split_class_images[s][cname] for s in SPLITS)
        for cname in V2_CLASS_NAMES.values()
    }
    negative_pct = round((100.0 * total_negatives / total_images), 2) if total_images else 0.0

    summary: dict[str, Any] = {
        "schema_version": "stage1_v2",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seed": seed,
        "output_dir": str(output_dir),
        "data_yaml": str(data_yaml_path),
        "classes": {str(k): v for k, v in V2_CLASS_NAMES.items()},
        "alpha_composite_bg_rgb": list(ALPHA_COMPOSITE_BG_RGB),
        "total_images": total_images,
        "total_positive_images": total_positives,
        "total_negative_images": total_negatives,
        "negative_percentage": negative_pct,
        "total_annotations": sum(overall_class_instances.values()),
        "overall_class_instances": overall_class_instances,
        "overall_class_images": overall_class_images,
        "source_buckets": dict(sorted(counters.source_buckets.items())),
        "splits": {
            split: {
                "total_images": counters.split_images[split],
                "positive_images": counters.split_positives[split],
                "negative_images": counters.split_negatives[split],
                "negative_percentage": round(
                    100.0 * counters.split_negatives[split] / counters.split_images[split], 2
                )
                if counters.split_images[split]
                else 0.0,
                "class_instances": counters.split_class_instances[split],
                "class_images": counters.split_class_images[split],
                "source_buckets": dict(sorted(counters.split_source_buckets[split].items())),
            }
            for split in SPLITS
        },
        "zero_split_leakage_verified": zero_leakage,
        "processing_stats": {
            "skipped_duplicates": counters.skipped_duplicates,
            "skipped_corrupt_images": counters.skipped_corrupt_images,
            "skipped_missing_labels": counters.skipped_missing_labels,
            "skipped_invalid_label_lines": counters.skipped_invalid_label_lines,
            "alpha_composited_images": counters.alpha_composited_images,
        },
        "coco_stats": counters.coco_stats,
        "synthetic_icon_stats": {
            "backgrounds": dict(sorted(counters.synthetic_bg_counts.items())),
            "kinds": dict(sorted(counters.synthetic_kind_counts.items())),
        },
        "notes": counters.notes,
    }

    summary_path = output_dir / "dataset_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if zip_output is not None:
        zip_path = create_dataset_zip(output_dir=output_dir, zip_output=zip_output)
        summary["zip_output"] = str(zip_path)
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    default_ml_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description=(
            "Build a leakage-free Stage 1 v2 YOLO dataset (0: handgun, 1: long_gun, "
            "2: bladed_weapon) with COCO val2017 and synthetic flat-icon hard negatives."
        )
    )
    parser.add_argument(
        "--base-dataset",
        type=Path,
        default=default_ml_dir / "prepared_dataset",
        help="Existing YOLO dataset to remap (default: ml/prepared_dataset). Pass 'none' to skip.",
    )
    parser.add_argument(
        "--long-gun-dir",
        type=Path,
        default=None,
        help="Optional YOLO-formatted long_gun folder (all boxes remapped to class 1: long_gun).",
    )
    parser.add_argument(
        "--download-coco-val",
        action="store_true",
        help="Download COCO val2017 images & annotations (cached in --cache-dir) as hard negatives.",
    )
    parser.add_argument(
        "--coco-images-dir",
        type=Path,
        default=None,
        help="Optional pre-extracted COCO val2017 images folder (bypasses download).",
    )
    parser.add_argument(
        "--coco-instances-json",
        type=Path,
        default=None,
        help="Optional pre-extracted COCO instances_val2017.json path (bypasses download).",
    )
    parser.add_argument(
        "--coco-limit",
        type=int,
        default=3000,
        help="Maximum COCO val2017 non-knife hard negatives to include (default: 3000).",
    )
    parser.add_argument(
        "--synthetic-icons",
        type=int,
        default=1200,
        help="Number of procedural flat-icon/UI graphic hard negatives to render (default: 1200).",
    )
    parser.add_argument(
        "--extra-negatives-dir",
        type=Path,
        default=None,
        help="Optional local folder of extra non-weapon images (do NOT include holdout eval files).",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=default_ml_dir / ".cache",
        help="Download cache directory for COCO archives (default: ml/.cache).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=default_ml_dir / "stage1_v2_dataset",
        help="Output YOLO dataset directory (default: ml/stage1_v2_dataset).",
    )
    parser.add_argument(
        "--zip-output",
        type=Path,
        default=None,
        help="Optional path to zip the built dataset for upload to Google Colab/Drive.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic random seed for splitting and synthetic icon rendering (default: 42).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%H:%M:%S",
    )
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    base_dataset: Path | None = args.base_dataset
    if base_dataset is not None and str(base_dataset).strip().lower() in ("", "none", "skip"):
        base_dataset = None

    summary = prepare_v2_dataset(
        output_dir=args.output_dir,
        base_dataset=base_dataset,
        long_gun_dir=args.long_gun_dir,
        download_coco_val=args.download_coco_val,
        coco_images_dir=args.coco_images_dir,
        coco_instances_json=args.coco_instances_json,
        coco_limit=args.coco_limit,
        synthetic_icons=args.synthetic_icons,
        extra_negatives_dir=args.extra_negatives_dir,
        cache_dir=args.cache_dir,
        zip_output=args.zip_output,
        seed=args.seed,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
