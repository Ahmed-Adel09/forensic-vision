#!/usr/bin/env python3
"""Prepare, validate, deduplicate, and split a 2-class weapon dataset for YOLO training.

Classes:
    0: pistol (maps VOC labels: pistol, gun, handgun)
    1: knife  (maps VOC labels: knife)

Example:
    python 1_group_a_training/prepare_dataset.py \
        --input-dir raw_weapons \
        --negatives-dir raw_backgrounds \
        --output-dir 1_group_a_training/dataset
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import math
import random
import shutil
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, UnidentifiedImageError

CLASS_NAMES: dict[int, str] = {0: "pistol", 1: "knife"}
VALID_CLASS_IDS: frozenset[int] = frozenset(CLASS_NAMES.keys())
VOC_CLASS_MAP: dict[str, int] = {
    "pistol": 0,
    "gun": 0,
    "handgun": 0,
    "knife": 1,
}
IMAGE_EXTENSIONS: frozenset[str] = frozenset(
    {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
)
IGNORED_TXT_NAMES: frozenset[str] = frozenset(
    {"classes.txt", "readme.txt", "notes.txt", "labels.txt", "obj.names"}
)
SPLIT_RATIOS: dict[str, float] = {"train": 0.70, "val": 0.15, "test": 0.15}

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("prepare_dataset")


@dataclass(frozen=True)
class SampleRecord:
    """Validated image sample ready for deduplicated splitting."""

    image_path: Path
    sha256: str
    yolo_lines: tuple[str, ...]
    class_ids: tuple[int, ...]
    source: str  # "yolo_txt", "voc_xml", or "negative"

    @property
    def is_negative(self) -> bool:
        return len(self.yolo_lines) == 0

    @property
    def bucket(self) -> str:
        unique = set(self.class_ids)
        if not unique:
            return "negative"
        if unique == {0}:
            return "pistol"
        if unique == {1}:
            return "knife"
        return "both"


def compute_sha256(file_path: Path) -> str:
    """Return the lowercase SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_image(image_path: Path) -> tuple[int, int] | None:
    """Verify an image opens and decodes cleanly with Pillow; return (width, height)."""
    try:
        with Image.open(image_path) as img:
            img.verify()
        with Image.open(image_path) as img:
            img.load()
            width, height = img.size
        if width <= 0 or height <= 0:
            logger.warning("Skipping image with non-positive dimensions (%dx%d): %s", width, height, image_path)
            return None
        return width, height
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        logger.warning("Skipping unreadable/corrupt image %s: %s", image_path, exc)
        return None


def validate_yolo_box(
    class_id: int,
    x_center: float,
    y_center: float,
    width: float,
    height: float,
) -> bool:
    """Return True if class_id in {0, 1}, coordinates are in [0, 1], and width/height > 0."""
    if class_id not in VALID_CLASS_IDS:
        return False
    values = (x_center, y_center, width, height)
    if not all(math.isfinite(v) for v in values):
        return False
    if not (0.0 <= x_center <= 1.0 and 0.0 <= y_center <= 1.0):
        return False
    if not (0.0 < width <= 1.0 and 0.0 < height <= 1.0):
        return False
    return True


def parse_yolo_txt(label_path: Path) -> tuple[list[str], list[int]] | None:
    """Parse and strictly validate a YOLO .txt annotation file."""
    try:
        raw_text = label_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        logger.warning("Skipping unreadable YOLO label %s: %s", label_path, exc)
        return None

    lines_out: list[str] = []
    class_ids: list[int] = []

    for line_no, raw_line in enumerate(raw_text.splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        parts = stripped.split()
        if len(parts) != 5:
            logger.warning(
                "Skipping %s (line %d): expected 5 fields, got %d",
                label_path,
                line_no,
                len(parts),
            )
            return None

        try:
            cls_float = float(parts[0])
            if not cls_float.is_integer():
                raise ValueError(f"non-integer class id {parts[0]!r}")
            cls_id = int(cls_float)
            xc, yc, bw, bh = (float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4]))
        except ValueError as exc:
            logger.warning("Skipping %s (line %d): parse error (%s)", label_path, line_no, exc)
            return None

        if not validate_yolo_box(cls_id, xc, yc, bw, bh):
            logger.warning(
                "Skipping %s (line %d): invalid YOLO annotation [%s]",
                label_path,
                line_no,
                stripped,
            )
            return None

        lines_out.append(f"{cls_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
        class_ids.append(cls_id)

    return lines_out, class_ids


def parse_voc_xml(xml_path: Path, img_width: int, img_height: int) -> tuple[list[str], list[int]] | None:
    """Convert a Pascal VOC .xml annotation file to validated YOLO lines."""
    try:
        tree = ET.parse(xml_path)
        root = tree.getroot()
    except (ET.ParseError, OSError) as exc:
        logger.warning("Skipping malformed VOC XML %s: %s", xml_path, exc)
        return None

    size_node = root.find("size")
    xml_w = img_width
    xml_h = img_height
    if size_node is not None:
        try:
            parsed_w = float(size_node.findtext("width", default="0"))
            parsed_h = float(size_node.findtext("height", default="0"))
            if parsed_w > 0 and parsed_h > 0:
                xml_w = int(round(parsed_w))
                xml_h = int(round(parsed_h))
        except ValueError:
            pass

    if xml_w <= 0 or xml_h <= 0:
        logger.warning("Skipping VOC XML %s: invalid image size (%d, %d)", xml_path, xml_w, xml_h)
        return None

    objects = root.findall("object")
    if not objects:
        return [], []

    lines_out: list[str] = []
    class_ids: list[int] = []
    skipped_unknown_objects = 0

    for idx, obj in enumerate(objects, start=1):
        raw_name = (obj.findtext("name") or "").strip().lower()
        if raw_name not in VOC_CLASS_MAP:
            logger.warning(
                "Ignoring unmapped VOC class %r in %s (object #%d)",
                raw_name,
                xml_path,
                idx,
            )
            skipped_unknown_objects += 1
            continue

        bndbox = obj.find("bndbox")
        if bndbox is None:
            logger.warning("Skipping %s (object #%d): missing <bndbox>", xml_path, idx)
            return None

        try:
            xmin = float(bndbox.findtext("xmin", default=""))
            ymin = float(bndbox.findtext("ymin", default=""))
            xmax = float(bndbox.findtext("xmax", default=""))
            ymax = float(bndbox.findtext("ymax", default=""))
        except ValueError:
            logger.warning("Skipping %s (object #%d): non-numeric <bndbox>", xml_path, idx)
            return None

        if xmax <= xmin or ymax <= ymin:
            logger.warning(
                "Skipping %s (object #%d): non-positive bbox (%.2f, %.2f, %.2f, %.2f)",
                xml_path,
                idx,
                xmin,
                ymin,
                xmax,
                ymax,
            )
            return None

        x_center = ((xmin + xmax) / 2.0) / xml_w
        y_center = ((ymin + ymax) / 2.0) / xml_h
        box_w = (xmax - xmin) / xml_w
        box_h = (ymax - ymin) / xml_h
        cls_id = VOC_CLASS_MAP[raw_name]

        if not validate_yolo_box(cls_id, x_center, y_center, box_w, box_h):
            logger.warning(
                "Skipping %s (object #%d): normalized bbox out of [0, 1] "
                "(xc=%.4f, yc=%.4f, w=%.4f, h=%.4f)",
                xml_path,
                idx,
                x_center,
                y_center,
                box_w,
                box_h,
            )
            return None

        lines_out.append(f"{cls_id} {x_center:.6f} {y_center:.6f} {box_w:.6f} {box_h:.6f}")
        class_ids.append(cls_id)

    if not lines_out and skipped_unknown_objects > 0:
        logger.warning(
            "Skipping %s: contained only unmapped VOC classes (%d objects)",
            xml_path,
            skipped_unknown_objects,
        )
        return None

    return lines_out, class_ids


def discover_images(root_dir: Path) -> list[Path]:
    """Recursively list image files in deterministic sorted order."""
    return sorted(
        (
            p
            for p in root_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        ),
        key=lambda p: p.relative_to(root_dir).as_posix().lower(),
    )


def build_label_index(input_dir: Path) -> tuple[dict[str, list[Path]], dict[str, list[Path]]]:
    """Index .txt and .xml label files under input_dir by stem for fallback lookup."""
    txt_by_stem: dict[str, list[Path]] = {}
    xml_by_stem: dict[str, list[Path]] = {}

    for path in sorted(input_dir.rglob("*"), key=lambda p: p.as_posix().lower()):
        if not path.is_file():
            continue
        suffix = path.suffix.lower()
        if suffix == ".txt" and path.name.lower() not in IGNORED_TXT_NAMES:
            txt_by_stem.setdefault(path.stem, []).append(path)
        elif suffix == ".xml":
            xml_by_stem.setdefault(path.stem, []).append(path)

    return txt_by_stem, xml_by_stem


def find_label_for_image(
    image_path: Path,
    input_dir: Path,
    txt_by_stem: dict[str, list[Path]],
    xml_by_stem: dict[str, list[Path]],
) -> tuple[Path | None, str | None]:
    """Find matching .txt or .xml label file for an image."""
    sibling_txt = image_path.with_suffix(".txt")
    if sibling_txt.is_file() and sibling_txt.name.lower() not in IGNORED_TXT_NAMES:
        return sibling_txt, "yolo_txt"

    sibling_xml = image_path.with_suffix(".xml")
    if sibling_xml.is_file():
        return sibling_xml, "voc_xml"

    # Check mirrored folder layouts (e.g., images/foo.jpg -> labels/foo.txt or Annotations/foo.xml)
    rel_parts = list(image_path.relative_to(input_dir).parts)
    for idx, part in enumerate(rel_parts[:-1]):
        if part.lower() in {"images", "jpegimages", "imgs"}:
            for label_folder, ext, kind in (
                ("labels", ".txt", "yolo_txt"),
                ("annotations", ".xml", "voc_xml"),
                ("Annotations", ".xml", "voc_xml"),
            ):
                candidate_parts = rel_parts.copy()
                candidate_parts[idx] = label_folder
                candidate = input_dir.joinpath(*candidate_parts).with_suffix(ext)
                if candidate.is_file():
                    return candidate, kind

    # Unique stem fallback
    stem = image_path.stem
    if len(txt_by_stem.get(stem, [])) == 1:
        return txt_by_stem[stem][0], "yolo_txt"
    if len(xml_by_stem.get(stem, [])) == 1:
        return xml_by_stem[stem][0], "voc_xml"

    return None, None


def allocate_split_counts(total: int) -> dict[str, int]:
    """Allocate `total` items into 70% train / 15% val / 15% test using largest remainder."""
    if total <= 0:
        return {"train": 0, "val": 0, "test": 0}
    if total == 1:
        return {"train": 1, "val": 0, "test": 0}
    if total == 2:
        return {"train": 1, "val": 1, "test": 0}

    raw = {split: total * ratio for split, ratio in SPLIT_RATIOS.items()}
    counts = {split: int(math.floor(val)) for split, val in raw.items()}
    remainder = total - sum(counts.values())

    order = sorted(
        SPLIT_RATIOS.keys(),
        key=lambda s: (raw[s] - counts[s], SPLIT_RATIOS[s]),
        reverse=True,
    )
    for split in order[:remainder]:
        counts[split] += 1

    # Guarantee non-empty val and test whenever total >= 3
    for split in ("val", "test"):
        if counts[split] == 0 and counts["train"] > 1:
            counts[split] += 1
            counts["train"] -= 1

    return counts


def stratified_split(records: list[SampleRecord], seed: int) -> dict[str, list[SampleRecord]]:
    """Split records into 70/15/15 train/val/test stratified by image-level class bucket."""
    rng = random.Random(seed)
    buckets: dict[str, list[SampleRecord]] = {}
    for rec in records:
        buckets.setdefault(rec.bucket, []).append(rec)

    splits: dict[str, list[SampleRecord]] = {"train": [], "val": [], "test": []}
    small_pool: list[SampleRecord] = []

    for bucket_name in sorted(buckets.keys()):
        items = buckets[bucket_name]
        rng.shuffle(items)
        if len(items) < 3:
            small_pool.extend(items)
            continue

        counts = allocate_split_counts(len(items))
        n_train = counts["train"]
        n_val = counts["val"]
        splits["train"].extend(items[:n_train])
        splits["val"].extend(items[n_train : n_train + n_val])
        splits["test"].extend(items[n_train + n_val :])

    if small_pool:
        rng.shuffle(small_pool)
        counts = allocate_split_counts(len(small_pool))
        n_train = counts["train"]
        n_val = counts["val"]
        splits["train"].extend(small_pool[:n_train])
        splits["val"].extend(small_pool[n_train : n_train + n_val])
        splits["test"].extend(small_pool[n_train + n_val :])

    for split_name in splits:
        splits[split_name].sort(key=lambda r: (r.image_path.name.lower(), r.sha256))

    return splits


def build_unique_filename(image_path: Path, sha256: str, used_names: set[str]) -> str:
    """Return a collision-free output filename preserving the original extension."""
    ext = image_path.suffix.lower()
    base = image_path.stem
    candidate = f"{base}{ext}"
    if candidate.lower() not in used_names:
        used_names.add(candidate.lower())
        return candidate

    candidate = f"{base}_{sha256[:8]}{ext}"
    suffix_idx = 1
    while candidate.lower() in used_names:
        candidate = f"{base}_{sha256[:8]}_{suffix_idx}{ext}"
        suffix_idx += 1
    used_names.add(candidate.lower())
    return candidate


def write_dataset(
    splits: dict[str, list[SampleRecord]],
    output_dir: Path,
    stats: dict[str, int],
    seed: int,
) -> tuple[dict, list[dict[str, str]]]:
    """Write YOLO images/labels, data.yaml, dataset_summary.json, and dataset_manifest.csv."""
    for split_name in ("train", "val", "test"):
        (output_dir / "images" / split_name).mkdir(parents=True, exist_ok=True)
        (output_dir / "labels" / split_name).mkdir(parents=True, exist_ok=True)

    manifest_rows: list[dict[str, str]] = []
    used_filenames: set[str] = set()

    split_summaries: dict[str, dict] = {}
    overall_class_instances = {name: 0 for name in CLASS_NAMES.values()}
    overall_class_images = {name: 0 for name in CLASS_NAMES.values()}
    total_images = 0
    total_negatives = 0
    total_annotations = 0

    for split_name in ("train", "val", "test"):
        records = splits[split_name]
        img_dir = output_dir / "images" / split_name
        lbl_dir = output_dir / "labels" / split_name

        class_instances = {name: 0 for name in CLASS_NAMES.values()}
        class_images = {name: 0 for name in CLASS_NAMES.values()}
        neg_count = 0

        for rec in records:
            out_name = build_unique_filename(rec.image_path, rec.sha256, used_filenames)
            out_img_path = img_dir / out_name
            out_lbl_path = lbl_dir / f"{Path(out_name).stem}.txt"

            shutil.copy2(rec.image_path, out_img_path)
            if rec.yolo_lines:
                out_lbl_path.write_text("\n".join(rec.yolo_lines) + "\n", encoding="utf-8")
            else:
                out_lbl_path.write_text("", encoding="utf-8")

            manifest_rows.append(
                {
                    "file_name": out_name,
                    "split": split_name,
                    "sha256": rec.sha256,
                }
            )

            total_images += 1
            if rec.is_negative:
                neg_count += 1
                total_negatives += 1
            else:
                for cls_id in rec.class_ids:
                    cls_name = CLASS_NAMES[cls_id]
                    class_instances[cls_name] += 1
                    overall_class_instances[cls_name] += 1
                    total_annotations += 1
                for cls_id in set(rec.class_ids):
                    cls_name = CLASS_NAMES[cls_id]
                    class_images[cls_name] += 1
                    overall_class_images[cls_name] += 1

        split_summaries[split_name] = {
            "total_images": len(records),
            "positive_images": len(records) - neg_count,
            "negative_images": neg_count,
            "class_instances": class_instances,
            "class_images": class_images,
        }

    summary = {
        "classes": {str(k): v for k, v in CLASS_NAMES.items()},
        "seed": seed,
        "split_ratios": SPLIT_RATIOS,
        "total_images": total_images,
        "total_positive_images": total_images - total_negatives,
        "total_negative_images": total_negatives,
        "total_annotations": total_annotations,
        "overall_class_instances": overall_class_instances,
        "overall_class_images": overall_class_images,
        "splits": split_summaries,
        "processing_stats": stats,
    }

    summary_path = output_dir / "dataset_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    manifest_path = output_dir / "dataset_manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["file_name", "split", "sha256"])
        writer.writeheader()
        writer.writerows(manifest_rows)

    # Also write a ready-to-use data.yaml inside output_dir for easy Colab zipping
    data_yaml_path = output_dir / "data.yaml"
    data_yaml_content = (
        "path: .\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n\n"
        "names:\n"
        "  0: pistol\n"
        "  1: knife\n"
    )
    data_yaml_path.write_text(data_yaml_content, encoding="utf-8")

    return summary, manifest_rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Validate, convert (VOC XML -> YOLO TXT), deduplicate (SHA-256), and split "
            "a 2-class weapon dataset (0: pistol, 1: knife) into 70/15/15 train/val/test."
        )
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        required=True,
        help="Directory containing raw images and YOLO .txt or Pascal VOC .xml labels.",
    )
    parser.add_argument(
        "--negatives-dir",
        type=Path,
        default=None,
        help="Optional directory of background images with no weapons (empty .txt labels created).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Destination directory for YOLO split dataset, dataset_summary.json, and dataset_manifest.csv.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible 70/15/15 splitting (default: 42).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_dir: Path = args.input_dir.resolve()
    negatives_dir: Path | None = args.negatives_dir.resolve() if args.negatives_dir else None
    output_dir: Path = args.output_dir.resolve()

    if not input_dir.is_dir():
        raise SystemExit(f"Error: --input-dir does not exist or is not a directory: {input_dir}")
    if negatives_dir is not None and not negatives_dir.is_dir():
        raise SystemExit(
            f"Error: --negatives-dir does not exist or is not a directory: {negatives_dir}"
        )

    stats: dict[str, int] = {
        "input_images_scanned": 0,
        "negatives_scanned": 0,
        "voc_xml_converted": 0,
        "skipped_corrupt_images": 0,
        "skipped_missing_labels": 0,
        "skipped_invalid_labels": 0,
        "skipped_duplicates": 0,
    }

    records: list[SampleRecord] = []
    seen_hashes: dict[str, Path] = {}

    logger.info("Scanning labeled input directory: %s", input_dir)
    txt_by_stem, xml_by_stem = build_label_index(input_dir)
    input_images = discover_images(input_dir)
    stats["input_images_scanned"] = len(input_images)

    for img_path in input_images:
        dims = validate_image(img_path)
        if dims is None:
            stats["skipped_corrupt_images"] += 1
            continue
        img_w, img_h = dims

        label_path, label_kind = find_label_for_image(img_path, input_dir, txt_by_stem, xml_by_stem)
        if label_path is None or label_kind is None:
            logger.warning("Skipping image with no matching .txt or .xml label: %s", img_path)
            stats["skipped_missing_labels"] += 1
            continue

        if label_kind == "yolo_txt":
            parsed = parse_yolo_txt(label_path)
        else:
            parsed = parse_voc_xml(label_path, img_w, img_h)

        if parsed is None:
            stats["skipped_invalid_labels"] += 1
            continue

        yolo_lines, class_ids = parsed
        file_hash = compute_sha256(img_path)
        if file_hash in seen_hashes:
            logger.info(
                "Skipping exact duplicate %s (matches %s, sha256=%s...)",
                img_path.name,
                seen_hashes[file_hash].name,
                file_hash[:12],
            )
            stats["skipped_duplicates"] += 1
            continue

        seen_hashes[file_hash] = img_path
        if label_kind == "voc_xml":
            stats["voc_xml_converted"] += 1

        records.append(
            SampleRecord(
                image_path=img_path,
                sha256=file_hash,
                yolo_lines=tuple(yolo_lines),
                class_ids=tuple(class_ids),
                source=label_kind,
            )
        )

    if negatives_dir is not None:
        logger.info("Scanning negatives directory: %s", negatives_dir)
        neg_images = discover_images(negatives_dir)
        stats["negatives_scanned"] = len(neg_images)

        for img_path in neg_images:
            if validate_image(img_path) is None:
                stats["skipped_corrupt_images"] += 1
                continue

            file_hash = compute_sha256(img_path)
            if file_hash in seen_hashes:
                logger.info(
                    "Skipping exact duplicate negative %s (matches %s, sha256=%s...)",
                    img_path.name,
                    seen_hashes[file_hash].name,
                    file_hash[:12],
                )
                stats["skipped_duplicates"] += 1
                continue

            seen_hashes[file_hash] = img_path
            records.append(
                SampleRecord(
                    image_path=img_path,
                    sha256=file_hash,
                    yolo_lines=(),
                    class_ids=(),
                    source="negative",
                )
            )

    if not records:
        raise SystemExit("Error: no valid images remained after validation. Nothing written.")

    logger.info("Splitting %d deduplicated images (70/15/15, seed=%d)...", len(records), args.seed)
    splits = stratified_split(records, seed=args.seed)

    output_dir.mkdir(parents=True, exist_ok=True)
    summary, _ = write_dataset(splits, output_dir, stats, seed=args.seed)

    logger.info("Dataset preparation complete -> %s", output_dir)
    logger.info(
        "Split totals | train=%d, val=%d, test=%d | negatives=%d | pistol_boxes=%d, knife_boxes=%d",
        summary["splits"]["train"]["total_images"],
        summary["splits"]["val"]["total_images"],
        summary["splits"]["test"]["total_images"],
        summary["total_negative_images"],
        summary["overall_class_instances"]["pistol"],
        summary["overall_class_instances"]["knife"],
    )
    logger.info(
        "Skipped | corrupt=%d, missing_lbl=%d, invalid_lbl=%d, duplicates=%d | VOC converted=%d",
        stats["skipped_corrupt_images"],
        stats["skipped_missing_labels"],
        stats["skipped_invalid_labels"],
        stats["skipped_duplicates"],
        stats["voc_xml_converted"],
    )


if __name__ == "__main__":
    main()
