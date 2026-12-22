#!/usr/bin/env python3
"""Assemble the Track 1 (Stage 2 v2) 6-class leakage-free crop dataset & Colab archive.

Target 6 classes:
  - revolver
  - semi_auto_pistol
  - kitchen_knife
  - folding_tactical_knife
  - graphic_icon              (all 1,499 real UI icons + ~700 seed=42 procedural icons)
  - non_weapon_false_positive (all 2,300 upgraded Open Images V7 + strong COCO hard negatives)

Strictly preserves every weapon crop's existing train/val/test split and source_sha256 from
`subtype_pseudolabels.csv` (applying any manual audit overrides CSV on top), samples
procedural icons atomically by `source_sha256` within each split, enforces zero split
leakage and zero overlap against `backend/tests/fixtures/demo_images/`, and builds a
CRC-verified POSIX-path archive at `ml/stage2_crops_v2.zip`.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import random
import shutil
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any

ML_DIR = Path(__file__).resolve().parent
REPO_ROOT = ML_DIR.parent

logger = logging.getLogger("build_stage2_v2_dataset")

IMAGE_EXTS: frozenset[str] = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"})
SPLITS: tuple[str, str, str] = ("train", "val", "test")
EXPECTED_6_CLASSES: tuple[str, ...] = (
    "folding_tactical_knife",
    "graphic_icon",
    "kitchen_knife",
    "non_weapon_false_positive",
    "revolver",
    "semi_auto_pistol",
)
VALID_SUBTYPES_BY_PARENT: dict[str, frozenset[str]] = {
    "handgun": frozenset({"revolver", "semi_auto_pistol"}),
    "bladed_weapon": frozenset({"kitchen_knife", "folding_tactical_knife"}),
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _resolve_pseudolabels_csv(source_path: Path, cache_dir: Path) -> Path:
    """Accept either a CSV file directly or a Google Drive ZIP containing subtype_pseudolabels.csv."""
    source_path = source_path.resolve()
    if source_path.is_file() and source_path.suffix.lower() == ".csv":
        return source_path
    if source_path.is_file() and source_path.suffix.lower() == ".zip":
        cache_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(source_path, "r") as zf:
            matches = [n for n in zf.namelist() if Path(n).name == "subtype_pseudolabels.csv"]
            if not matches:
                raise FileNotFoundError(f"subtype_pseudolabels.csv not found inside {source_path}")
            for name in zf.namelist():
                if not name.endswith("/"):
                    (cache_dir / Path(name).name).write_bytes(zf.read(name))
        extracted = cache_dir / "subtype_pseudolabels.csv"
        if not extracted.is_file():
            raise FileNotFoundError(f"Failed to extract {extracted}")
        return extracted
    raise FileNotFoundError(f"Pseudolabels source not found: {source_path}")


def _sample_synth_icons_by_sha(
    synth_dir: Path,
    split_targets: dict[str, int],
    seed: int = 42,
) -> tuple[list[dict[str, str]], dict[str, int]]:
    """Sample procedural icon crops atomically by `source_sha256` within each split."""
    manifest_path = synth_dir / "crop_manifest.csv"
    rows = list(csv.DictReader(manifest_path.open("r", encoding="utf-8", newline="")))

    by_split_sha: dict[str, dict[str, list[dict[str, str]]]] = {
        s: defaultdict(list) for s in SPLITS
    }
    for row in rows:
        by_split_sha[row["split"]][row["source_sha256"]].append(row)

    rng = random.Random(seed)
    selected_rows: list[dict[str, str]] = []
    counts_by_split: dict[str, int] = {}

    for split in SPLITS:
        target = int(split_targets[split])
        sha_keys = sorted(by_split_sha[split].keys())
        rng.shuffle(sha_keys)

        chosen_split_rows: list[dict[str, str]] = []
        for sha in sha_keys:
            grp = by_split_sha[split][sha]
            if len(chosen_split_rows) >= target:
                break
            # If adding this group overshoots target by more than stopping now, check closeness
            if len(chosen_split_rows) + len(grp) > target and (
                (len(chosen_split_rows) + len(grp) - target) > (target - len(chosen_split_rows))
            ):
                continue
            chosen_split_rows.extend(grp)

        selected_rows.extend(chosen_split_rows)
        counts_by_split[split] = len(chosen_split_rows)

    return selected_rows, counts_by_split


def build_stage2_v2_dataset(
    pseudolabels_path: Path,
    overrides_csv: Path | None = None,
    pos_dir: Path = ML_DIR / "stage2_crops_pos",
    real_icons_dir: Path = ML_DIR / "stage2_crops_real_icons",
    synth_icons_dir: Path = ML_DIR / "stage2_crops_icons",
    neg_v2_dir: Path = ML_DIR / "stage2_crops_neg_v2",
    output_dir: Path = ML_DIR / "stage2_crops_v2",
    zip_output: Path = ML_DIR / "stage2_crops_v2.zip",
    synth_train_target: int = 490,
    synth_val_target: int = 105,
    synth_test_target: int = 105,
    seed: int = 42,
) -> dict[str, Any]:
    cache_dir = (ML_DIR / ".cache" / "stage2_v2_autolabel").resolve()
    resolved_pseudo_csv = _resolve_pseudolabels_csv(pseudolabels_path, cache_dir)
    logger.info("Using subtype pseudolabels: %s", resolved_pseudo_csv)

    demo_dir = REPO_ROOT / "backend" / "tests" / "fixtures" / "demo_images"
    demo_shas = {sha256_file(p) for p in demo_dir.glob("*") if p.is_file()}
    logger.info("Loaded %d holdout demo_images SHAs for strict leakage exclusion", len(demo_shas))

    # 1. Load manual overrides (if provided)
    overrides_by_crop: dict[str, dict[str, str]] = {}
    if overrides_csv is not None and overrides_csv.is_file():
        with overrides_csv.open("r", encoding="utf-8-sig", newline="") as fh:
            for row in csv.DictReader(fh):
                cf = row["crop_filename"].strip().replace("\\", "/")
                overrides_by_crop[cf] = {
                    "split": row["split"].strip(),
                    "source_sha256": row["source_sha256"].strip(),
                    "parent_class": row["parent_class"].strip(),
                    "corrected_subtype": row["corrected_subtype"].strip(),
                }
        logger.info("Loaded %d override rows from %s", len(overrides_by_crop), overrides_csv)
    else:
        logger.info("No overrides CSV found/provided; using raw pseudolabels.")

    # 2. Load weapon positive crops + join with pseudolabels & apply overrides
    pos_dir = pos_dir.resolve()
    pos_manifest_rows = list(
        csv.DictReader((pos_dir / "crop_manifest.csv").open("r", encoding="utf-8", newline=""))
    )
    pos_by_crop = {
        r["crop_filename"].strip().replace("\\", "/"): r for r in pos_manifest_rows
    }

    pseudo_rows = list(
        csv.DictReader(resolved_pseudo_csv.open("r", encoding="utf-8-sig", newline=""))
    )
    assert len(pseudo_rows) == len(pos_by_crop), (
        f"Pseudolabel count {len(pseudo_rows)} != stage2_crops_pos count {len(pos_by_crop)}"
    )

    overrides_matched = 0
    labels_flipped = 0
    flipped_details: list[dict[str, str]] = []
    excluded_demo_crops: list[dict[str, str]] = []
    weapon_entries: list[tuple[Path, dict[str, str]]] = []

    for prow in pseudo_rows:
        orig_rel = prow["crop_filename"].strip().replace("\\", "/")
        if orig_rel not in pos_by_crop:
            raise KeyError(f"Pseudolabel crop not found in stage2_crops_pos: {orig_rel}")
        pos_row = pos_by_crop[orig_rel]

        split = prow["split"].strip()
        sha = prow["source_sha256"].strip()
        parent_cls = prow["parent_class"].strip()
        pred_sub = prow["pred_subtype"].strip()

        assert split == pos_row["split"], f"Split mismatch on {orig_rel}: {split} vs {pos_row['split']}"
        assert sha == pos_row["source_sha256"], f"SHA mismatch on {orig_rel}"
        assert parent_cls == pos_row["class_name"], f"Parent class mismatch on {orig_rel}"

        if sha in demo_shas:
            excluded_demo_crops.append(
                {
                    "crop_filename": orig_rel,
                    "split": split,
                    "source_sha256": sha,
                    "parent_class": parent_cls,
                    "pred_subtype": pred_sub,
                }
            )
            continue

        final_sub = pred_sub
        if orig_rel in overrides_by_crop:
            ov = overrides_by_crop[orig_rel]
            assert ov["split"] == split, f"Override split mismatch on {orig_rel}"
            assert ov["source_sha256"] == sha, f"Override SHA mismatch on {orig_rel}"
            assert ov["parent_class"] == parent_cls, f"Override parent mismatch on {orig_rel}"
            corrected = ov["corrected_subtype"]
            assert corrected in VALID_SUBTYPES_BY_PARENT[parent_cls], (
                f"Invalid override subtype {corrected!r} for parent {parent_cls!r}"
            )
            overrides_matched += 1
            if corrected != pred_sub:
                labels_flipped += 1
                flipped_details.append(
                    {
                        "crop_filename": orig_rel,
                        "split": split,
                        "parent_class": parent_cls,
                        "from": pred_sub,
                        "to": corrected,
                    }
                )
            final_sub = corrected

        assert final_sub in VALID_SUBTYPES_BY_PARENT[parent_cls], (
            f"Invalid subtype {final_sub!r} for parent {parent_cls!r}"
        )

        src_file = pos_dir / orig_rel
        assert src_file.is_file(), f"Missing positive crop file: {src_file}"
        new_rel = f"{split}/{final_sub}/{src_file.name}"
        out_row = dict(pos_row)
        out_row["crop_filename"] = new_rel
        out_row["class_name"] = final_sub
        out_row["source_pool"] = "pos_weapon_autolabel"
        weapon_entries.append((src_file, out_row))

    assert overrides_matched == len(overrides_by_crop), (
        f"Some override rows did not match pseudolabels: matched={overrides_matched}/{len(overrides_by_crop)}"
    )
    logger.info(
        "Weapon crops prepared: %d kept (excluded %d demo_images holdout crops) | overrides_matched=%d | labels_flipped=%d",
        len(weapon_entries),
        len(excluded_demo_crops),
        overrides_matched,
        labels_flipped,
    )

    # 3. Real UI icons (all 1,499) + deterministic seed=42 procedural icons (~700)
    real_icons_dir = real_icons_dir.resolve()
    real_icon_rows = list(
        csv.DictReader((real_icons_dir / "crop_manifest.csv").open("r", encoding="utf-8", newline=""))
    )
    real_icon_entries: list[tuple[Path, dict[str, str]]] = []
    for r in real_icon_rows:
        rel = r["crop_filename"].strip().replace("\\", "/")
        src_file = real_icons_dir / rel
        assert src_file.is_file(), f"Missing real icon crop: {src_file}"
        out_row = dict(r)
        out_row["crop_filename"] = f"{r['split']}/graphic_icon/{src_file.name}"
        out_row["class_name"] = "graphic_icon"
        out_row["source_pool"] = "real_icons"
        real_icon_entries.append((src_file, out_row))

    synth_icons_dir = synth_icons_dir.resolve()
    synth_rows, synth_split_counts = _sample_synth_icons_by_sha(
        synth_dir=synth_icons_dir,
        split_targets={
            "train": synth_train_target,
            "val": synth_val_target,
            "test": synth_test_target,
        },
        seed=seed,
    )
    synth_icon_entries: list[tuple[Path, dict[str, str]]] = []
    for r in synth_rows:
        rel = r["crop_filename"].strip().replace("\\", "/")
        src_file = synth_icons_dir / rel
        assert src_file.is_file(), f"Missing synthetic icon crop: {src_file}"
        out_row = dict(r)
        out_row["crop_filename"] = f"{r['split']}/graphic_icon/{src_file.name}"
        out_row["class_name"] = "graphic_icon"
        out_row["source_pool"] = "synth_icons_subset"
        synth_icon_entries.append((src_file, out_row))

    logger.info(
        "graphic_icon prepared: %d real + %d synth (%s) = %d total",
        len(real_icon_entries),
        len(synth_icon_entries),
        synth_split_counts,
        len(real_icon_entries) + len(synth_icon_entries),
    )

    # 4. Upgraded hard negatives v2 (all 2,300)
    neg_v2_dir = neg_v2_dir.resolve()
    neg_v2_rows = list(
        csv.DictReader((neg_v2_dir / "crop_manifest.csv").open("r", encoding="utf-8", newline=""))
    )
    neg_v2_entries: list[tuple[Path, dict[str, str]]] = []
    for r in neg_v2_rows:
        rel = r["crop_filename"].strip().replace("\\", "/")
        src_file = neg_v2_dir / rel
        assert src_file.is_file(), f"Missing hard-negative v2 crop: {src_file}"
        out_row = dict(r)
        out_row["crop_filename"] = f"{r['split']}/non_weapon_false_positive/{src_file.name}"
        out_row["class_name"] = "non_weapon_false_positive"
        out_row["source_pool"] = "hard_negatives_v2"
        neg_v2_entries.append((src_file, out_row))

    logger.info("non_weapon_false_positive prepared: %d crops", len(neg_v2_entries))

    # 5. Assemble ml/stage2_crops_v2/ and verify ALL hard invariants
    output_dir = output_dir.resolve()
    if output_dir.exists():
        shutil.rmtree(output_dir)
    for sp in SPLITS:
        (output_dir / sp).mkdir(parents=True, exist_ok=True)

    all_entries = weapon_entries + real_icon_entries + synth_icon_entries + neg_v2_entries
    seen_dests: set[str] = set()
    split_shas: dict[str, set[str]] = {s: set() for s in SPLITS}
    split_counts: dict[str, dict[str, int]] = {s: {} for s in SPLITS}
    pool_counts: dict[str, int] = defaultdict(int)
    manifest_out_rows: list[dict[str, str]] = []

    for src_file, row in all_entries:
        rel = row["crop_filename"]
        if rel in seen_dests:
            raise RuntimeError(f"Filename collision in stage2_crops_v2: {rel}")
        seen_dests.add(rel)

        dst_file = output_dir / rel
        dst_file.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_file, dst_file)

        sp = row["split"]
        cls = row["class_name"]
        split_shas[sp].add(row["source_sha256"])
        split_counts[sp][cls] = split_counts[sp].get(cls, 0) + 1
        pool_counts[row["source_pool"]] += 1
        manifest_out_rows.append(row)

    # Hard invariant 1: Exact 6 classes in train, val, and test
    for sp in SPLITS:
        found = tuple(sorted(split_counts[sp].keys()))
        assert found == EXPECTED_6_CLASSES, f"Class mismatch in {sp}: {found} != {EXPECTED_6_CLASSES}"

    # Hard invariant 2: Zero source_sha256 overlap across splits
    assert split_shas["train"].isdisjoint(split_shas["val"]), "Leakage: train vs val!"
    assert split_shas["train"].isdisjoint(split_shas["test"]), "Leakage: train vs test!"
    assert split_shas["val"].isdisjoint(split_shas["test"]), "Leakage: val vs test!"

    # Hard invariant 3: Zero SHA-256 overlap against backend/tests/fixtures/demo_images/
    all_v2_shas = split_shas["train"] | split_shas["val"] | split_shas["test"]
    demo_overlap = len(all_v2_shas & demo_shas)
    assert demo_overlap == 0, f"Leakage against demo_images: {demo_overlap} overlapping SHAs!"

    # Write crop_manifest.csv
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
        "source_pool",
    ]
    manifest_out_path = output_dir / "crop_manifest.csv"
    with manifest_out_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(manifest_out_rows)

    class_totals = {
        cls: sum(split_counts[s][cls] for s in SPLITS) for cls in EXPECTED_6_CLASSES
    }
    ordered_split_counts = {
        s: {cls: split_counts[s][cls] for cls in EXPECTED_6_CLASSES} for s in SPLITS
    }

    summary: dict[str, Any] = {
        "dataset_version": "stage2_v2",
        "crop_padding": 0.10,
        "alpha_composite_bg_rgb": [128, 128, 128],
        "min_crop_size": 16,
        "seed": seed,
        "classes": list(EXPECTED_6_CLASSES),
        "total_crops": len(manifest_out_rows),
        "class_totals": class_totals,
        "split_source_image_counts": {s: len(split_shas[s]) for s in SPLITS},
        "split_class_crop_counts": ordered_split_counts,
        "source_pool_crop_counts": dict(sorted(pool_counts.items())),
        "synth_icon_split_counts": synth_split_counts,
        "overrides_csv": str(overrides_csv.resolve()) if (overrides_csv and overrides_csv.is_file()) else None,
        "overrides_matched": overrides_matched,
        "overrides_labels_flipped": labels_flipped,
        "flipped_crops": flipped_details,
        "excluded_demo_holdout_crops": len(excluded_demo_crops),
        "excluded_demo_crop_details": excluded_demo_crops,
        "overlap_with_demo_images": demo_overlap,
        "zero_split_leakage_verified": True,
    }
    summary_out_path = output_dir / "dataset_summary.json"
    summary_out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Independent on-disk verification before zipping
    disk_imgs = sorted(
        p.relative_to(output_dir).as_posix()
        for p in output_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )
    reloaded_rows = list(csv.DictReader(manifest_out_path.open("r", encoding="utf-8", newline="")))
    reloaded_summary = json.loads(summary_out_path.read_text(encoding="utf-8"))
    manifest_imgs = sorted(r["crop_filename"] for r in reloaded_rows)
    assert len(disk_imgs) == len(reloaded_rows) == reloaded_summary["total_crops"], (
        f"Count mismatch: disk={len(disk_imgs)}, manifest={len(reloaded_rows)}, summary={reloaded_summary['total_crops']}"
    )
    assert disk_imgs == manifest_imgs, "Disk image paths do not match crop_manifest.csv!"

    # Package ml/stage2_crops_v2.zip with POSIX '/' paths at archive root & CRC verify
    zip_output = zip_output.resolve()
    if zip_output.exists():
        zip_output.unlink()
    with zipfile.ZipFile(zip_output, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(output_dir.rglob("*")):
            if p.is_file():
                zf.write(p, arcname=p.relative_to(output_dir).as_posix())

    with zipfile.ZipFile(zip_output, "r") as zf:
        bad_member = zf.testzip()
        assert bad_member is None, f"CRC corruption in zip member: {bad_member}"
        names = zf.namelist()
        assert all("\\" not in n for n in names), "Non-POSIX backslash found in zip archive!"
        top_level = {n.split("/")[0] for n in names}
        expected_top = {"train", "val", "test", "crop_manifest.csv", "dataset_summary.json"}
        assert top_level == expected_top, f"Unexpected zip root entries: {sorted(top_level)}"
        assert "crop_manifest.csv" in names and "dataset_summary.json" in names
        zip_imgs = [n for n in names if Path(n).suffix.lower() in IMAGE_EXTS]
        assert len(zip_imgs) == reloaded_summary["total_crops"], (
            f"Zip image count {len(zip_imgs)} != summary total_crops {reloaded_summary['total_crops']}"
        )
        for sp in SPLITS:
            zip_sp_classes = tuple(sorted({n.split("/")[1] for n in zip_imgs if n.startswith(f"{sp}/")}))
            assert zip_sp_classes == EXPECTED_6_CLASSES, (
                f"Zip classes mismatch in {sp}: {zip_sp_classes}"
            )

    zip_bytes = zip_output.stat().st_size
    zip_mb = round(zip_bytes / (1024 * 1024), 2)
    summary["zip_path"] = str(zip_output)
    summary["zip_bytes"] = zip_bytes
    summary["zip_mb"] = zip_mb
    summary["zip_image_count"] = len(zip_imgs)
    summary["zip_crc_ok"] = True
    summary["zip_posix_only"] = True
    summary_out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Re-write only dataset_summary.json in zip? Keep zip summary clean & deterministic
    # (zip already contains complete dataset_summary.json; keep zip_mb reported in stdout + local summary)
    logger.info(
        "[OK] Built %s (%.2f MB, %d images, CRC OK, POSIX '/', 0 leakage, 0 demo overlap)",
        zip_output,
        zip_mb,
        len(zip_imgs),
    )
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Assemble the Stage 2 v2 6-class leakage-free crop dataset and Colab zip."
    )
    parser.add_argument(
        "--pseudolabels",
        type=Path,
        required=True,
        help="Path to subtype_pseudolabels.csv OR Google Drive ZIP containing it.",
    )
    parser.add_argument(
        "--overrides-csv",
        type=Path,
        default=None,
        help="Optional manual_subtype_overrides.csv exported from audit_low_margin.html.",
    )
    parser.add_argument("--pos-dir", type=Path, default=ML_DIR / "stage2_crops_pos")
    parser.add_argument("--real-icons-dir", type=Path, default=ML_DIR / "stage2_crops_real_icons")
    parser.add_argument("--synth-icons-dir", type=Path, default=ML_DIR / "stage2_crops_icons")
    parser.add_argument("--neg-v2-dir", type=Path, default=ML_DIR / "stage2_crops_neg_v2")
    parser.add_argument("--output-dir", type=Path, default=ML_DIR / "stage2_crops_v2")
    parser.add_argument("--zip-output", type=Path, default=ML_DIR / "stage2_crops_v2.zip")
    parser.add_argument("--synth-train-target", type=int, default=490)
    parser.add_argument("--synth-val-target", type=int, default=105)
    parser.add_argument("--synth-test-target", type=int, default=105)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%H:%M:%S",
    )
    args = parse_args()
    summary = build_stage2_v2_dataset(
        pseudolabels_path=args.pseudolabels,
        overrides_csv=args.overrides_csv,
        pos_dir=args.pos_dir,
        real_icons_dir=args.real_icons_dir,
        synth_icons_dir=args.synth_icons_dir,
        neg_v2_dir=args.neg_v2_dir,
        output_dir=args.output_dir,
        zip_output=args.zip_output,
        synth_train_target=args.synth_train_target,
        synth_val_target=args.synth_val_target,
        synth_test_target=args.synth_test_target,
        seed=args.seed,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
