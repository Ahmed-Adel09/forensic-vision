#!/usr/bin/env python3
"""Build upgraded Stage 2 v2 real-world hard negatives (`ml/stage2_crops_neg_v2`).

Combines two disjoint non-weapon sources into ONE leakage-free `ml/build_stage2_crops.py` run:
  Source A — Open Images V7 (validation + test splits only via public HTTPS CSVs + S3 URLs):
    * Strictly excludes ANY ImageID containing ANY weapon annotation.
    * Targets weapon-shaped handheld tools & devices (Drill, Flashlight, Microphone, Camera,
      Wrench, Screwdriver, Hammer, Stapler, Hair dryer, Tool, Power plugs and sockets,
      Mobile phone, Remote control, Corded phone, Telephone, Chisel, Ratchet, Binoculars,
      Scissors, Torch).
    * Downloads ~1,500 unique non-weapon images concurrently into `ml/.cache/openimages_hardneg/images/`.
    * Mines Stage 1 v2 (`models/stage1/best.onnx` @ conf=0.12) FP proposals + balanced GT confuser
      boxes (target ~1,200 crops; min 20px; IoU > 0.7 deduplicated per image).

  Source B — Upgraded COCO val2017 slice (reusing `ml/.cache/coco2017` + `ml/stage2_pool_coco`):
    * Mines genuine Stage 1 v2@0.12 and v1@0.35 FP proposals across 3,000 non-knife COCO images.
    * Keeps only strong handheld confusers (cell phone, remote, hair drier, scissors, bottle,
      fork, spoon, baseball bat) — explicitly DROPPING umbrella and handbag.
    * Tops up so Source A + Source B combined hits ~2,300 total crops (IoU > 0.7 deduplicated).

Guarantees `zero_split_leakage_verified = true` and 0 SHA-256 overlap with
`backend/tests/fixtures/demo_images/` and `ml/stage2_crops_pos/`.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import logging
import random
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from PIL import Image

ML_DIR = Path(__file__).resolve().parent
REPO_ROOT = ML_DIR.parent
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.engine.detector import Stage1Detector
from app.engine.extractors import ALPHA_COMPOSITE_BG_RGB, decode_image_with_metadata

logger = logging.getLogger("build_hard_negatives_v2")

# Open Images V7 official public HTTPS endpoints (V7 shares V5 validation/test bbox CSVs)
OI_CLASS_DESC_URL = "https://storage.googleapis.com/openimages/v7/oidv7-class-descriptions-boxable.csv"
OI_VAL_BBOX_URL = "https://storage.googleapis.com/openimages/v5/validation-annotations-bbox.csv"
OI_TEST_BBOX_URL = "https://storage.googleapis.com/openimages/v5/test-annotations-bbox.csv"
OI_S3_IMAGE_TEMPLATE = "https://s3.amazonaws.com/open-images-dataset/{split}/{image_id}.jpg"

# Strict weapon exclusion substrings (case-insensitive)
WEAPON_EXCLUSION_SUBSTRINGS: tuple[str, ...] = (
    "weapon",
    "gun",
    "handgun",
    "pistol",
    "rifle",
    "shotgun",
    "knife",
    "dagger",
    "sword",
    "axe",
    "machete",
    "firearm",
    "bomb",
    "missile",
    "grenade",
)

# Exact case-insensitive Open Images V7 boxable DisplayNames for weapon-shaped confusers
# (Exact lowercase matching avoids false substring hits like "Stool" for "Tool" or "Saxophone" for "Phone")
OI_CONFUSER_DISPLAY_NAMES: frozenset[str] = frozenset(
    {
        "drill (tool)",
        "drill",
        "flashlight",
        "torch",
        "microphone",
        "camera",
        "wrench",
        "screwdriver",
        "hammer",
        "stapler",
        "hair dryer",
        "tool",
        "power plugs and sockets",
        "mobile phone",
        "remote control",
        "corded phone",
        "telephone",
        "chisel",
        "ratchet (device)",
        "binoculars",
        "scissors",
    }
)

# Strong handheld COCO confusers ONLY — explicitly excludes umbrella & handbag
STRONG_COCO_CONFUSERS: frozenset[str] = frozenset(
    {
        "cell phone",
        "remote",
        "hair drier",
        "scissors",
        "bottle",
        "fork",
        "spoon",
        "baseball bat",
    }
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def box_iou_xyxy(
    a: tuple[float, float, float, float], b: tuple[float, float, float, float]
) -> float:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    denom = area_a + area_b - inter
    return inter / denom if denom > 0.0 else 0.0


def download_cached(url: str, dest: Path, timeout: int = 120) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 0:
        logger.info("Using cached file: %s (%.2f MB)", dest.name, dest.stat().st_size / (1024 * 1024))
        return dest
    tmp = dest.with_suffix(dest.suffix + ".part")
    logger.info("Downloading %s -> %s", url, dest)
    req = urllib.request.Request(url, headers={"User-Agent": "ForensicVisionHardNegV2/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp, tmp.open("wb") as fh:
        total = int(resp.headers.get("Content-Length") or 0)
        got = 0
        next_mb = 25
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            fh.write(chunk)
            got += len(chunk)
            if got // (1024 * 1024) >= next_mb:
                logger.info(
                    "  %s: %d MB / %d MB",
                    dest.name,
                    got // (1024 * 1024),
                    total // (1024 * 1024) if total else 0,
                )
                next_mb += 25
    tmp.replace(dest)
    return dest


def _try_add_box_xyxy(
    kept_xyxy: list[tuple[float, float, float, float]],
    kept_lines: list[str],
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    img_w: int,
    img_h: int,
    min_px: float = 20.0,
    iou_thresh: float = 0.7,
) -> tuple[bool, bool]:
    """Validate, IoU-deduplicate, and append one pixel xyxy box as YOLO normalized text."""
    x1 = max(0.0, min(float(img_w), float(x1)))
    y1 = max(0.0, min(float(img_h), float(y1)))
    x2 = max(0.0, min(float(img_w), float(x2)))
    y2 = max(0.0, min(float(img_h), float(y2)))
    if (x2 - x1) < min_px or (y2 - y1) < min_px:
        return False, False
    bw = (x2 - x1) / img_w
    bh = (y2 - y1) / img_h
    if bw <= 0.02 or bh <= 0.02:
        return False, False
    cand = (x1, y1, x2, y2)
    if any(box_iou_xyxy(cand, prev) > iou_thresh for prev in kept_xyxy):
        return False, True
    kept_xyxy.append(cand)
    bcx = ((x1 + x2) / 2.0) / img_w
    bcy = ((y1 + y2) / 2.0) / img_h
    kept_lines.append(f"0 {bcx:.6f} {bcy:.6f} {bw:.6f} {bh:.6f}")
    return True, False


def _load_forbidden_shas() -> tuple[set[str], set[str]]:
    demo_dir = REPO_ROOT / "backend" / "tests" / "fixtures" / "demo_images"
    demo_shas = {sha256_file(p) for p in demo_dir.glob("*") if p.is_file()} if demo_dir.is_dir() else set()
    pos_manifest = ML_DIR / "stage2_crops_pos" / "crop_manifest.csv"
    pos_shas: set[str] = set()
    if pos_manifest.is_file():
        with pos_manifest.open("r", encoding="utf-8", newline="") as fh:
            pos_shas = {row["source_sha256"] for row in csv.DictReader(fh) if row.get("source_sha256")}
    return demo_shas, pos_shas


def _download_one_oi_image(split: str, image_id: str, images_cache: Path) -> tuple[str, str, Path | None]:
    dest = images_cache / f"{split}_{image_id}.jpg"
    if dest.is_file() and dest.stat().st_size > 1000:
        return split, image_id, dest
    url = OI_S3_IMAGE_TEMPLATE.format(split=split, image_id=image_id)
    tmp = dest.with_suffix(".jpg.part")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "ForensicVisionHardNegV2/1.0"})
        with urllib.request.urlopen(req, timeout=20) as resp:
            data = resp.read()
        if len(data) < 1000:
            return split, image_id, None
        # Validate decodable image before caching
        with Image.open(io.BytesIO(data)) as im:
            im.load()
            if im.width < 32 or im.height < 32:
                return split, image_id, None
        tmp.write_bytes(data)
        tmp.replace(dest)
        return split, image_id, dest
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        return split, image_id, None


def prepare_openimages_source(
    cache_dir: Path,
    v2_detector: Stage1Detector,
    forbidden_shas: set[str],
    download_target: int = 1500,
    oi_crop_target: int = 1200,
    v2_conf: float = 0.12,
    seed: int = 42,
    max_workers: int = 20,
) -> tuple[list[tuple[str, Path, list[str]]], dict[str, Any]]:
    """Download non-weapon Open Images confusers, mine v2@0.12 FPs, and pair with balanced GT boxes."""
    rng = random.Random(seed)
    cache_dir = cache_dir.resolve()
    images_cache = cache_dir / "images"
    images_cache.mkdir(parents=True, exist_ok=True)

    cd_csv = download_cached(OI_CLASS_DESC_URL, cache_dir / "oidv7-class-descriptions-boxable.csv")
    val_csv = download_cached(OI_VAL_BBOX_URL, cache_dir / "validation-annotations-bbox.csv")
    test_csv = download_cached(OI_TEST_BBOX_URL, cache_dir / "test-annotations-bbox.csv")

    # 1. Parse boxable class descriptions
    weapon_mids: dict[str, str] = {}
    confuser_mids: dict[str, str] = {}
    with cd_csv.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            mid = row["LabelName"].strip()
            disp = row["DisplayName"].strip()
            low = disp.lower()
            if any(tok in low for tok in WEAPON_EXCLUSION_SUBSTRINGS):
                weapon_mids[mid] = disp
            elif low in OI_CONFUSER_DISPLAY_NAMES:
                confuser_mids[mid] = disp

    logger.info("Open Images excluded weapon classes (%d): %s", len(weapon_mids), sorted(weapon_mids.values()))
    logger.info("Open Images matched confuser classes (%d): %s", len(confuser_mids), sorted(confuser_mids.values()))

    # 2. Pass 1: find ALL weapon ImageIDs across validation + test, and collect confuser boxes
    weapon_image_ids: set[str] = set()
    raw_confuser_boxes: dict[tuple[str, str], list[tuple[str, float, float, float, float]]] = defaultdict(list)
    total_bbox_rows = 0

    for split_name, csv_path in (("validation", val_csv), ("test", test_csv)):
        with csv_path.open("r", encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                total_bbox_rows += 1
                img_id = row["ImageID"]
                mid = row["LabelName"]
                if mid in weapon_mids:
                    weapon_image_ids.add(img_id)
                elif mid in confuser_mids:
                    if row.get("IsGroupOf", "0") == "1":
                        continue
                    try:
                        xmin = float(row["XMin"])
                        xmax = float(row["XMax"])
                        ymin = float(row["YMin"])
                        ymax = float(row["YMax"])
                    except ValueError:
                        continue
                    if xmax > xmin and ymax > ymin:
                        raw_confuser_boxes[(split_name, img_id)].append(
                            (confuser_mids[mid], xmin, ymin, xmax, ymax)
                        )

    # Strictly purge any ImageID that contains ANY weapon annotation
    clean_confuser_images: dict[tuple[str, str], list[tuple[str, float, float, float, float]]] = {}
    purged_overlap = 0
    class_available_imgs: Counter[str] = Counter()
    class_available_boxes: Counter[str] = Counter()
    by_class_keys: dict[str, list[tuple[str, str]]] = defaultdict(list)

    for (split_name, img_id), boxes in raw_confuser_boxes.items():
        if img_id in weapon_image_ids:
            purged_overlap += 1
            continue
        clean_confuser_images[(split_name, img_id)] = boxes
        seen_c = set()
        for cname, *_ in boxes:
            class_available_boxes[cname] += 1
            if cname not in seen_c:
                seen_c.add(cname)
                class_available_imgs[cname] += 1
                by_class_keys[cname].append((split_name, img_id))

    logger.info(
        "Open Images scanned %d bbox rows | excluded %d weapon ImageIDs (%d also had confusers) | "
        "%d clean non-weapon confuser images available",
        total_bbox_rows,
        len(weapon_image_ids),
        purged_overlap,
        len(clean_confuser_images),
    )

    # 3. Balanced round-robin selection across confuser classes (with download buffer for 404s)
    for cname in sorted(by_class_keys.keys()):
        by_class_keys[cname].sort()
        rng.shuffle(by_class_keys[cname])

    ordered_classes = sorted(by_class_keys.keys(), key=lambda c: len(by_class_keys[c]))
    selected_candidates: list[tuple[str, str]] = []
    seen_keys: set[tuple[str, str]] = set()
    cursors = {c: 0 for c in ordered_classes}
    buffer_limit = int(download_target * 1.25)

    while len(selected_candidates) < buffer_limit:
        progressed = False
        for cname in ordered_classes:
            lst = by_class_keys[cname]
            while cursors[cname] < len(lst) and lst[cursors[cname]] in seen_keys:
                cursors[cname] += 1
            if cursors[cname] < len(lst):
                key = lst[cursors[cname]]
                cursors[cname] += 1
                seen_keys.add(key)
                selected_candidates.append(key)
                progressed = True
                if len(selected_candidates) >= buffer_limit:
                    break
        if not progressed:
            break

    # 4. Concurrent download up to download_target valid images
    logger.info(
        "Downloading up to %d Open Images from %d balanced candidates (workers=%d) ...",
        download_target,
        len(selected_candidates),
        max_workers,
    )
    t_dl = time.monotonic()
    downloaded_items: list[tuple[str, str, Path]] = []
    failed_dl = 0

    # Submit in waves so we stop promptly once we hit download_target
    wave_idx = 0
    while len(downloaded_items) < download_target and wave_idx < len(selected_candidates):
        remaining = download_target - len(downloaded_items)
        batch_sz = min(len(selected_candidates) - wave_idx, max(remaining + 40, 100))
        batch = selected_candidates[wave_idx : wave_idx + batch_sz]
        wave_idx += batch_sz

        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = [pool.submit(_download_one_oi_image, sp, iid, images_cache) for sp, iid in batch]
            for fut in as_completed(futs):
                sp, iid, path = fut.result()
                if path is not None:
                    downloaded_items.append((sp, iid, path))
                else:
                    failed_dl += 1
        logger.info(
            "  OI download progress: %d/%d valid (failed=%d, %.1fs)",
            len(downloaded_items),
            download_target,
            failed_dl,
            time.monotonic() - t_dl,
        )

    downloaded_items.sort(key=lambda t: (t[0], t[1]))
    downloaded_items = downloaded_items[:download_target]
    logger.info("Cached %d valid Open Images in %.1fs", len(downloaded_items), time.monotonic() - t_dl)

    # 5. Mine Stage 1 v2@0.12 across ALL downloaded Open Images + gather balanced GT confuser boxes
    t_mine = time.monotonic()
    kept_xyxy_by_key: dict[tuple[str, str], list[tuple[float, float, float, float]]] = defaultdict(list)
    kept_lines_by_key: dict[tuple[str, str], list[str]] = defaultdict(list)
    dims_by_key: dict[tuple[str, str], tuple[int, int]] = {}
    path_by_key: dict[tuple[str, str], Path] = {}

    mined_v2 = 0
    skipped_iou_mined = 0
    skipped_forbidden = 0

    for idx, (sp, iid, img_path) in enumerate(downloaded_items, start=1):
        if sha256_file(img_path) in forbidden_shas:
            skipped_forbidden += 1
            continue
        try:
            dec = decode_image_with_metadata(img_path.read_bytes(), alpha_bg_rgb=ALPHA_COMPOSITE_BG_RGB)
        except Exception:
            continue
        key = (sp, iid)
        dims_by_key[key] = (dec.width, dec.height)
        path_by_key[key] = img_path

        dets = sorted(
            v2_detector.detect(dec.image_rgb, conf_threshold=v2_conf)[0],
            key=lambda d: -d.confidence,
        )
        for det in dets:
            added, is_dup = _try_add_box_xyxy(
                kept_xyxy_by_key[key],
                kept_lines_by_key[key],
                det.bbox_x1,
                det.bbox_y1,
                det.bbox_x2,
                det.bbox_y2,
                dec.width,
                dec.height,
                min_px=20.0,
                iou_thresh=0.7,
            )
            if added:
                mined_v2 += 1
            elif is_dup:
                skipped_iou_mined += 1

        if idx % 300 == 0 or idx == len(downloaded_items):
            logger.info(
                "  OI v2@%.2f mined %d/%d (%.1fs) | mined=%d iou_dup=%d",
                v2_conf,
                idx,
                len(downloaded_items),
                time.monotonic() - t_mine,
                mined_v2,
                skipped_iou_mined,
            )

    # Pair with balanced GT confuser boxes up to oi_crop_target
    needed_gt = max(0, oi_crop_target - mined_v2)
    gt_by_class: dict[str, list[tuple[tuple[str, str], float, float, float, float]]] = defaultdict(list)
    for key in sorted(path_by_key.keys()):
        iw, ih = dims_by_key[key]
        for cname, xmin, ymin, xmax, ymax in clean_confuser_images.get(key, []):
            x1, y1, x2, y2 = xmin * iw, ymin * ih, xmax * iw, ymax * ih
            if (x2 - x1) >= 20.0 and (y2 - y1) >= 20.0:
                gt_by_class[cname].append((key, x1, y1, x2, y2))

    for cname in gt_by_class:
        rng.shuffle(gt_by_class[cname])

    gt_classes_order = sorted(gt_by_class.keys(), key=lambda c: len(gt_by_class[c]))
    gt_cursors = {c: 0 for c in gt_classes_order}
    added_gt = 0
    skipped_iou_gt = 0
    gt_class_kept: Counter[str] = Counter()

    while added_gt < needed_gt:
        progressed = False
        for cname in gt_classes_order:
            lst = gt_by_class[cname]
            while gt_cursors[cname] < len(lst):
                key, x1, y1, x2, y2 = lst[gt_cursors[cname]]
                gt_cursors[cname] += 1
                iw, ih = dims_by_key[key]
                added, is_dup = _try_add_box_xyxy(
                    kept_xyxy_by_key[key],
                    kept_lines_by_key[key],
                    x1,
                    y1,
                    x2,
                    y2,
                    iw,
                    ih,
                    min_px=20.0,
                    iou_thresh=0.7,
                )
                if added:
                    added_gt += 1
                    gt_class_kept[cname] += 1
                    progressed = True
                    break
                if is_dup:
                    skipped_iou_gt += 1
            if added_gt >= needed_gt:
                break
        if not progressed:
            break

    oi_records: list[tuple[str, Path, list[str]]] = []
    for key, lines in sorted(kept_lines_by_key.items()):
        if lines:
            sp, iid = key
            oi_records.append((f"oi_{sp[:3]}_{iid}", path_by_key[key], lines))

    oi_stats = {
        "excluded_weapon_classes": sorted(weapon_mids.values()),
        "excluded_weapon_image_ids": len(weapon_image_ids),
        "matched_confuser_classes": {
            c: {
                "available_clean_images": class_available_imgs[c],
                "available_clean_boxes": class_available_boxes[c],
                "kept_gt_boxes": gt_class_kept[c],
            }
            for c in sorted(confuser_mids.values())
        },
        "downloaded_valid_images": len(downloaded_items),
        "failed_downloads": failed_dl,
        "skipped_forbidden_shas": skipped_forbidden,
        "mined_v2_boxes": mined_v2,
        "added_gt_boxes": added_gt,
        "skipped_iou_mined": skipped_iou_mined,
        "skipped_iou_gt": skipped_iou_gt,
        "nonempty_images": len(oi_records),
        "total_boxes": mined_v2 + added_gt,
    }
    return oi_records, oi_stats


def prepare_coco_source(
    coco_pool_dir: Path,
    coco_instances_json: Path,
    v2_detector: Stage1Detector,
    v1_detector: Stage1Detector,
    forbidden_shas: set[str],
    coco_box_target: int,
    v2_conf: float = 0.12,
    v1_conf: float = 0.35,
    seed: int = 42,
) -> tuple[list[tuple[str, Path, list[str]]], dict[str, Any]]:
    """Mine v2@0.12 + v1@0.35 FPs on non-knife COCO images + top up with strong handheld confusers."""
    rng = random.Random(seed + 101)
    coco = json.loads(coco_instances_json.read_text(encoding="utf-8"))
    cat_name = {int(c["id"]): str(c["name"]).strip().lower() for c in coco["categories"]}
    img_meta_by_stem = {Path(str(im["file_name"])).stem: im for im in coco["images"]}
    knife_img_ids = {
        int(a["image_id"])
        for a in coco["annotations"]
        if int(a["category_id"]) == 49 or cat_name.get(int(a["category_id"])) == "knife"
    }

    strong_boxes_by_iid: dict[int, list[tuple[str, float, float, float, float]]] = defaultdict(list)
    for ann in coco["annotations"]:
        iid = int(ann["image_id"])
        if iid in knife_img_ids:
            continue
        cname = cat_name.get(int(ann["category_id"]), "")
        if cname in STRONG_COCO_CONFUSERS:
            x, y, w, h = (float(v) for v in ann["bbox"])
            if w >= 20.0 and h >= 20.0:
                strong_boxes_by_iid[iid].append((cname, x, y, x + w, y + h))

    pool_imgs = sorted(p for p in (coco_pool_dir / "images").rglob("*") if p.is_file())
    if not pool_imgs:
        raise FileNotFoundError(f"No COCO pool images found under {coco_pool_dir / 'images'}")

    img_to_meta: dict[Path, dict[str, Any]] = {}
    matched = 0
    for img_path in pool_imgs:
        orig_stem = re.sub(r"^(?:coco_conf|coco_scene)_", "", img_path.stem)
        meta = img_meta_by_stem.get(orig_stem)
        if meta is not None:
            matched += 1
            img_to_meta[img_path] = meta

    match_ratio = matched / len(pool_imgs)
    logger.info("COCO match check: %d/%d (%.2f%%)", matched, len(pool_imgs), match_ratio * 100.0)
    if match_ratio < 0.90:
        raise RuntimeError(f"COCO match rate too low: {matched}/{len(pool_imgs)}")

    t0 = time.monotonic()
    kept_xyxy_by_path: dict[Path, list[tuple[float, float, float, float]]] = defaultdict(list)
    kept_lines_by_path: dict[Path, list[str]] = defaultdict(list)
    dims_by_path: dict[Path, tuple[int, int]] = {}

    mined_v2 = 0
    mined_v1 = 0
    skipped_iou_mined = 0
    skipped_forbidden = 0

    for idx, img_path in enumerate(pool_imgs, start=1):
        if sha256_file(img_path) in forbidden_shas:
            skipped_forbidden += 1
            continue
        dec = decode_image_with_metadata(img_path.read_bytes(), alpha_bg_rgb=ALPHA_COMPOSITE_BG_RGB)
        dims_by_path[img_path] = (dec.width, dec.height)

        v2_dets = sorted(
            v2_detector.detect(dec.image_rgb, conf_threshold=v2_conf)[0],
            key=lambda d: -d.confidence,
        )
        for det in v2_dets:
            added, is_dup = _try_add_box_xyxy(
                kept_xyxy_by_path[img_path],
                kept_lines_by_path[img_path],
                det.bbox_x1,
                det.bbox_y1,
                det.bbox_x2,
                det.bbox_y2,
                dec.width,
                dec.height,
                min_px=20.0,
                iou_thresh=0.7,
            )
            if added:
                mined_v2 += 1
            elif is_dup:
                skipped_iou_mined += 1

        v1_dets = sorted(
            v1_detector.detect(dec.image_rgb, conf_threshold=v1_conf)[0],
            key=lambda d: -d.confidence,
        )
        for det in v1_dets:
            added, is_dup = _try_add_box_xyxy(
                kept_xyxy_by_path[img_path],
                kept_lines_by_path[img_path],
                det.bbox_x1,
                det.bbox_y1,
                det.bbox_x2,
                det.bbox_y2,
                dec.width,
                dec.height,
                min_px=20.0,
                iou_thresh=0.7,
            )
            if added:
                mined_v1 += 1
            elif is_dup:
                skipped_iou_mined += 1

        if idx % 500 == 0 or idx == len(pool_imgs):
            logger.info(
                "  COCO mined %d/%d (%.1fs) | v2@%.2f=%d v1@%.2f=%d iou_dup=%d",
                idx,
                len(pool_imgs),
                time.monotonic() - t0,
                v2_conf,
                mined_v2,
                v1_conf,
                mined_v1,
                skipped_iou_mined,
            )

    # Top up with balanced strong handheld COCO confusers (NO umbrella, NO handbag)
    needed_gt = max(0, coco_box_target - (mined_v2 + mined_v1))
    gt_by_class: dict[str, list[tuple[Path, float, float, float, float]]] = defaultdict(list)
    for img_path in sorted(dims_by_path.keys()):
        meta = img_to_meta.get(img_path)
        if meta is None:
            continue
        iid = int(meta["id"])
        if iid in knife_img_ids:
            continue
        for cname, x1, y1, x2, y2 in strong_boxes_by_iid.get(iid, []):
            gt_by_class[cname].append((img_path, x1, y1, x2, y2))

    for cname in gt_by_class:
        rng.shuffle(gt_by_class[cname])

    gt_order = sorted(gt_by_class.keys(), key=lambda c: len(gt_by_class[c]))
    gt_cursors = {c: 0 for c in gt_order}
    added_gt = 0
    skipped_iou_gt = 0
    gt_class_kept: Counter[str] = Counter()

    while added_gt < needed_gt:
        progressed = False
        for cname in gt_order:
            lst = gt_by_class[cname]
            while gt_cursors[cname] < len(lst):
                img_path, x1, y1, x2, y2 = lst[gt_cursors[cname]]
                gt_cursors[cname] += 1
                iw, ih = dims_by_path[img_path]
                added, is_dup = _try_add_box_xyxy(
                    kept_xyxy_by_path[img_path],
                    kept_lines_by_path[img_path],
                    x1,
                    y1,
                    x2,
                    y2,
                    iw,
                    ih,
                    min_px=20.0,
                    iou_thresh=0.7,
                )
                if added:
                    added_gt += 1
                    gt_class_kept[cname] += 1
                    progressed = True
                    break
                if is_dup:
                    skipped_iou_gt += 1
            if added_gt >= needed_gt:
                break
        if not progressed:
            break

    coco_records: list[tuple[str, Path, list[str]]] = []
    for img_path, lines in sorted(kept_lines_by_path.items()):
        if lines:
            coco_records.append((f"coco_{img_path.stem}", img_path, lines))

    coco_stats = {
        "matched_images": matched,
        "total_pool_images": len(pool_imgs),
        "strong_confusers_used": sorted(STRONG_COCO_CONFUSERS),
        "dropped_confusers": ["handbag", "umbrella"],
        "skipped_forbidden_shas": skipped_forbidden,
        "mined_v2_boxes": mined_v2,
        "mined_v1_boxes": mined_v1,
        "added_strong_gt_boxes": added_gt,
        "gt_class_kept": dict(sorted(gt_class_kept.items())),
        "skipped_iou_mined": skipped_iou_mined,
        "skipped_iou_gt": skipped_iou_gt,
        "nonempty_images": len(coco_records),
        "total_boxes": mined_v2 + mined_v1 + added_gt,
    }
    return coco_records, coco_stats


def build_hard_negatives_v2(
    oi_cache_dir: Path = ML_DIR / ".cache" / "openimages_hardneg",
    coco_pool_dir: Path = ML_DIR / "stage2_pool_coco",
    coco_instances_json: Path = ML_DIR / ".cache" / "coco2017" / "annotations" / "instances_val2017.json",
    pool_dir: Path = ML_DIR / "stage2_pool_neg_v2",
    output_dir: Path = ML_DIR / "stage2_crops_neg_v2",
    oi_download_target: int = 1500,
    oi_crop_target: int = 1200,
    total_crop_target: int = 2300,
    v2_conf: float = 0.12,
    v1_conf: float = 0.35,
    seed: int = 42,
) -> dict[str, Any]:
    demo_shas, pos_shas = _load_forbidden_shas()
    forbidden_shas = demo_shas | pos_shas
    logger.info(
        "Loaded exclusion guards: %d demo_images SHAs, %d stage2_crops_pos SHAs",
        len(demo_shas),
        len(pos_shas),
    )

    v2_detector = Stage1Detector(REPO_ROOT / "models" / "stage1" / "best.onnx", provider="CPUExecutionProvider")
    v1_detector = Stage1Detector(
        REPO_ROOT / "models" / "stage1_v1_backup" / "best.onnx", provider="CPUExecutionProvider"
    )

    # Source A — Open Images V7
    oi_records, oi_stats = prepare_openimages_source(
        cache_dir=oi_cache_dir,
        v2_detector=v2_detector,
        forbidden_shas=forbidden_shas,
        download_target=oi_download_target,
        oi_crop_target=oi_crop_target,
        v2_conf=v2_conf,
        seed=seed,
    )

    # Source B — Upgraded COCO val2017 slice
    coco_box_target = max(400, total_crop_target - oi_stats["total_boxes"])
    coco_records, coco_stats = prepare_coco_source(
        coco_pool_dir=coco_pool_dir,
        coco_instances_json=coco_instances_json,
        v2_detector=v2_detector,
        v1_detector=v1_detector,
        forbidden_shas=forbidden_shas,
        coco_box_target=coco_box_target,
        v2_conf=v2_conf,
        v1_conf=v1_conf,
        seed=seed,
    )

    # Assemble unified pool (Source A + Source B) for ONE leakage-free build_stage2_crops.py run
    pool_dir = pool_dir.resolve()
    if pool_dir.exists():
        shutil.rmtree(pool_dir)
    pool_imgs = pool_dir / "images"
    pool_lbls = pool_dir / "labels"
    pool_imgs.mkdir(parents=True, exist_ok=True)
    pool_lbls.mkdir(parents=True, exist_ok=True)

    seen_pool_shas: set[str] = set()
    written_images = 0
    written_boxes = 0
    for stem, src_path, lines in oi_records + coco_records:
        sha = sha256_file(src_path)
        if sha in seen_pool_shas or sha in forbidden_shas:
            continue
        seen_pool_shas.add(sha)
        dst_img = pool_imgs / f"{stem}{src_path.suffix.lower()}"
        dst_lbl = pool_lbls / f"{stem}.txt"
        dst_lbl.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_path, dst_img)
        dst_lbl.write_text("\n".join(lines) + "\n", encoding="utf-8")
        written_images += 1
        written_boxes += len(lines)

    logger.info(
        "Assembled unified hard-negative v2 pool: %d images, %d boxes -> %s",
        written_images,
        written_boxes,
        pool_dir,
    )

    output_dir = output_dir.resolve()
    if output_dir.exists():
        shutil.rmtree(output_dir)
    cmd = [
        sys.executable,
        str(ML_DIR / "build_stage2_crops.py"),
        "--images-dir",
        str(pool_imgs),
        "--labels-dir",
        str(pool_lbls),
        "--force-class",
        "non_weapon_false_positive",
        "--crop-padding",
        "0.10",
        "--min-crop-size",
        "16",
        "--seed",
        str(seed),
        "--output-dir",
        str(output_dir),
    ]
    subprocess.run(cmd, check=True)

    summary = json.loads((output_dir / "dataset_summary.json").read_text(encoding="utf-8"))
    assert summary["zero_split_leakage_verified"] is True, "Split leakage detected!"

    with (output_dir / "crop_manifest.csv").open("r", encoding="utf-8", newline="") as fh:
        neg_shas = {row["source_sha256"] for row in csv.DictReader(fh) if row.get("source_sha256")}

    ov_demo = len(neg_shas & demo_shas)
    ov_pos = len(neg_shas & pos_shas)
    assert ov_demo == 0, f"Overlap with demo_images: {ov_demo}"
    assert ov_pos == 0, f"Overlap with stage2_crops_pos: {ov_pos}"

    report = {
        "pool_dir": str(pool_dir),
        "output_dir": str(output_dir),
        "source_a_openimages": oi_stats,
        "source_b_coco": coco_stats,
        "unified_pool_images": written_images,
        "unified_pool_boxes": written_boxes,
        "overlap_with_demo_images": ov_demo,
        "overlap_with_stage2_crops_pos": ov_pos,
        "crop_dataset_summary": summary,
    }
    (output_dir / "hard_negatives_v2_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build upgraded Stage 2 v2 real-world hard negatives (Open Images V7 + COCO val2017)."
    )
    parser.add_argument("--oi-download-target", type=int, default=1500)
    parser.add_argument("--oi-crop-target", type=int, default=1200)
    parser.add_argument("--total-crop-target", type=int, default=2300)
    parser.add_argument("--v2-conf", type=float, default=0.12)
    parser.add_argument("--v1-conf", type=float, default=0.35)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=ML_DIR / "stage2_crops_neg_v2")
    return parser.parse_args()


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%H:%M:%S",
    )
    args = parse_args()
    report = build_hard_negatives_v2(
        oi_download_target=args.oi_download_target,
        oi_crop_target=args.oi_crop_target,
        total_crop_target=args.total_crop_target,
        v2_conf=args.v2_conf,
        v1_conf=args.v1_conf,
        seed=args.seed,
        output_dir=args.output_dir,
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
