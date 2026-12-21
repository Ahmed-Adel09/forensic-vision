#!/usr/bin/env python3
"""Download official clean weapon detection data (ari-dasci/OD-WeaponDetection) and COCO128 negatives.

Downloads ONLY the official University of Granada (DaSCI) Pascal VOC detection sets:
  - `Pistol detection` (3,000 images + 3,000 Pascal VOC .xml annotations, ~247 MB)
  - `Knife_detection`  (2,078 images + 2,078 Pascal VOC .xml annotations, ~625 MB)
via concurrent HTTP requests to `raw.githubusercontent.com` (with `gdown` fallback to the
official Google Drive archive if GitHub API is unavailable), plus Ultralytics COCO128
everyday background negatives (excluding COCO class 43 `knife`).

Outputs:
    - 1_group_a_training/raw_weapons/ : Clean images + Pascal VOC .xml annotations (`pistol`, `knife`)
    - 1_group_a_training/negatives/   : Real everyday background photos from COCO128 (no knife class 43)

Usage:
    python 1_group_a_training/download_and_prepare.py
"""

from __future__ import annotations

import argparse
import logging
import shutil
import tempfile
import threading
import time
import urllib.parse
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_RAW_WEAPONS_DIR = SCRIPT_DIR / "raw_weapons"
DEFAULT_NEGATIVES_DIR = SCRIPT_DIR / "negatives"

GH_OWNER = "ari-dasci"
GH_REPO = "OD-WeaponDetection"
GH_BRANCH = "master"
OD_WEAPON_GDRIVE_ID = "1Szc920DAh5kU8Qk38Doq0znEVR1QmTZS"
COCO128_URL = "https://ultralytics.com/assets/coco128.zip"
COCO_KNIFE_CLASS_ID = 43
IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".webp"})

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("download_and_prepare")


def build_http_session(pool_size: int = 20) -> requests.Session:
    """Create a thread-safe Requests session with connection pooling and retries."""
    session = requests.Session()
    retry = Retry(
        total=4,
        backoff_factor=0.6,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=("GET",),
    )
    adapter = HTTPAdapter(
        pool_connections=pool_size,
        pool_maxsize=pool_size,
        max_retries=retry,
    )
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    session.headers.update({"User-Agent": "forensic-vision-mvp/1.0"})
    return session


def fetch_github_folder_pairs(
    session: requests.Session,
    folder_name: str,
    images_subdir: str,
    xmls_subdir: str,
) -> list[tuple[str, str, str]]:
    """Return list of (raw_image_rel_path, raw_xml_rel_path, ext) from GitHub Trees API."""
    root_url = f"https://api.github.com/repos/{GH_OWNER}/{GH_REPO}/git/trees/{GH_BRANCH}"
    root_data = session.get(root_url, timeout=30).json()
    folder_sha = next(
        (e["sha"] for e in root_data.get("tree", []) if e["path"] == folder_name),
        None,
    )
    if folder_sha is None:
        raise RuntimeError(f"Folder {folder_name!r} not found in {GH_OWNER}/{GH_REPO}")

    sub_url = f"https://api.github.com/repos/{GH_OWNER}/{GH_REPO}/git/trees/{folder_sha}?recursive=1"
    sub_data = session.get(sub_url, timeout=30).json()
    if sub_data.get("truncated"):
        logger.warning("GitHub tree for %s was truncated!", folder_name)

    img_prefix = f"{images_subdir}/"
    xml_prefix = f"{xmls_subdir}/"

    xml_by_stem: dict[str, str] = {}
    img_entries: list[tuple[str, str, str]] = []

    for entry in sub_data.get("tree", []):
        if entry.get("type") != "blob":
            continue
        rel_path: str = entry["path"]
        p = Path(rel_path)
        if rel_path.startswith(xml_prefix) and p.suffix.lower() == ".xml":
            xml_by_stem[p.stem.lower()] = f"{folder_name}/{rel_path}"
        elif rel_path.startswith(img_prefix) and p.suffix.lower() in IMAGE_EXTENSIONS:
            img_entries.append((p.stem.lower(), f"{folder_name}/{rel_path}", p.suffix.lower()))

    img_entries.sort(key=lambda item: item[1].lower())
    pairs: list[tuple[str, str, str]] = []
    for stem_lc, img_repo_path, ext in img_entries:
        xml_repo_path = xml_by_stem.get(stem_lc)
        if xml_repo_path is not None:
            pairs.append((img_repo_path, xml_repo_path, ext))

    return pairs


def download_raw_file(session: requests.Session, repo_rel_path: str, dest: Path) -> int:
    """Download a single file from raw.githubusercontent.com; skip if non-empty file already exists."""
    if dest.is_file() and dest.stat().st_size > 0:
        return dest.stat().st_size

    encoded = urllib.parse.quote(repo_rel_path, safe="/")
    url = f"https://raw.githubusercontent.com/{GH_OWNER}/{GH_REPO}/{GH_BRANCH}/{encoded}"
    tmp_dest = dest.with_suffix(dest.suffix + ".part")
    with session.get(url, stream=True, timeout=60) as resp:
        resp.raise_for_status()
        with tmp_dest.open("wb") as handle:
            for chunk in resp.iter_content(chunk_size=65536):
                if chunk:
                    handle.write(chunk)
    tmp_dest.replace(dest)
    return dest.stat().st_size


def download_via_github_raw(output_dir: Path, workers: int = 16) -> dict[str, int]:
    """Concurrently download official Pistol detection & Knife_detection pairs into raw_weapons/."""
    session = build_http_session(pool_size=workers + 4)

    specs = [
        ("pistol", "Pistol detection", "Weapons", "xmls"),
        ("knife", "Knife_detection", "Images", "annotations"),
    ]

    jobs: list[tuple[str, str, Path]] = []  # (category, repo_rel_path, dest_path)
    pair_counts: dict[str, int] = {}

    for prefix, folder_name, img_sub, xml_sub in specs:
        pairs = fetch_github_folder_pairs(session, folder_name, img_sub, xml_sub)
        pair_counts[prefix] = len(pairs)
        sub_out = output_dir / prefix
        sub_out.mkdir(parents=True, exist_ok=True)
        for idx, (img_rel, xml_rel, ext) in enumerate(pairs, start=1):
            stem = f"{prefix}_{idx:05d}"
            jobs.append((prefix, img_rel, sub_out / f"{stem}{ext}"))
            jobs.append((prefix, xml_rel, sub_out / f"{stem}.xml"))

    total_files = len(jobs)
    logger.info(
        "Queued %d files (%d pistol pairs, %d knife pairs) across %d worker threads...",
        total_files,
        pair_counts["pistol"],
        pair_counts["knife"],
        workers,
    )

    completed = 0
    failed = 0
    total_bytes = 0
    t_start = time.monotonic()
    lock = threading.Lock()

    def _run_one(item: tuple[str, str, Path]) -> tuple[bool, int, str]:
        _, repo_rel, dest = item
        try:
            nbytes = download_raw_file(session, repo_rel, dest)
            return True, nbytes, repo_rel
        except Exception as exc:
            return False, 0, f"{repo_rel}: {exc}"

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_run_one, job) for job in jobs]
        for fut in as_completed(futures):
            ok, nbytes, info = fut.result()
            with lock:
                completed += 1
                if ok:
                    total_bytes += nbytes
                else:
                    failed += 1
                    logger.warning("Download failed: %s", info)
                if completed % 500 == 0 or completed == total_files:
                    elapsed = max(0.1, time.monotonic() - t_start)
                    mb = total_bytes / (1024 * 1024)
                    speed = mb / elapsed
                    logger.info(
                        "Progress: %d/%d files (%.1f%%) | %.1f MB (%.2f MB/s) | failed=%d",
                        completed,
                        total_files,
                        (completed / total_files) * 100.0,
                        mb,
                        speed,
                        failed,
                    )

    if failed > 0:
        logger.warning("Completed with %d failed file downloads (skipped pairs will be ignored by prepare_dataset.py).", failed)

    return {
        "pistol_pairs": pair_counts["pistol"],
        "knife_pairs": pair_counts["knife"],
        "downloaded_files": completed - failed,
        "failed_files": failed,
    }


def download_via_gdown_fallback(output_dir: Path) -> dict[str, int]:
    """Fallback: download official full OD-WeaponDetection zip via gdown and extract Pistol + Knife."""
    import gdown

    with tempfile.TemporaryDirectory(prefix="od_weapon_gdrive_") as tmp_str:
        tmp_dir = Path(tmp_str)
        archive = tmp_dir / "od_weapons.zip"
        logger.info("Downloading official OD-WeaponDetection archive via gdown...")
        gdown.download(id=OD_WEAPON_GDRIVE_ID, output=str(archive), quiet=False)
        extract_dir = tmp_dir / "extracted"
        with zipfile.ZipFile(archive, "r") as zf:
            zf.extractall(extract_dir)

        counts: dict[str, int] = {}
        for prefix, folder, img_sub, xml_sub in (
            ("pistol", "Pistol detection", "Weapons", "xmls"),
            ("knife", "Knife_detection", "Images", "annotations"),
        ):
            root = next((p for p in extract_dir.rglob(folder) if p.is_dir()), None)
            if root is None:
                raise FileNotFoundError(f"Could not find {folder!r} in extracted archive")
            xml_by_stem = {p.stem.lower(): p for p in (root / xml_sub).rglob("*.xml")}
            imgs = sorted(
                p for p in (root / img_sub).rglob("*")
                if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
            )
            dest = output_dir / prefix
            dest.mkdir(parents=True, exist_ok=True)
            paired = 0
            for idx, img_p in enumerate(imgs, start=1):
                xml_p = xml_by_stem.get(img_p.stem.lower())
                if xml_p is None:
                    continue
                stem = f"{prefix}_{idx:05d}"
                shutil.copy2(img_p, dest / f"{stem}{img_p.suffix.lower()}")
                shutil.copy2(xml_p, dest / f"{stem}.xml")
                paired += 1
            counts[f"{prefix}_pairs"] = paired
        return counts


def prepare_official_weapons(output_dir: Path, clean: bool = True, workers: int = 16) -> dict[str, int]:
    """Download clean official ari-dasci/OD-WeaponDetection images + Pascal VOC .xml files."""
    if clean and output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        return download_via_github_raw(output_dir, workers=workers)
    except Exception as exc:
        logger.warning("GitHub raw download failed (%s); falling back to gdown...", exc)
        return download_via_gdown_fallback(output_dir)


def prepare_coco128_negatives(output_dir: Path) -> dict[str, int]:
    """Download Ultralytics coco128.zip and copy non-knife images (excluding class 43) as negatives."""
    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="coco128_dl_") as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        zip_path = tmp_dir / "coco128.zip"

        logger.info("Downloading COCO128 from %s ...", COCO128_URL)
        req = urllib.request.Request(
            COCO128_URL,
            headers={"User-Agent": "forensic-vision-mvp/1.0"},
        )
        with urllib.request.urlopen(req, timeout=120) as resp, zip_path.open("wb") as out_f:
            shutil.copyfileobj(resp, out_f)

        extract_dir = tmp_dir / "extracted"
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(extract_dir)

        images = sorted(
            p
            for p in extract_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        label_by_stem = {p.stem: p for p in extract_dir.rglob("*.txt") if p.is_file()}

        copied = 0
        excluded_knife = 0
        for img_path in images:
            lbl_path = label_by_stem.get(img_path.stem)
            has_knife = False
            if lbl_path is not None:
                for line in lbl_path.read_text(encoding="utf-8").splitlines():
                    parts = line.strip().split()
                    if not parts:
                        continue
                    try:
                        if int(float(parts[0])) == COCO_KNIFE_CLASS_ID:
                            has_knife = True
                            break
                    except ValueError:
                        continue

            if has_knife:
                excluded_knife += 1
                continue

            shutil.copy2(img_path, output_dir / f"coco128_{img_path.name}")
            copied += 1

    logger.info(
        "COCO128 negatives ready -> %s | total_coco128=%d, excluded_knife(43)=%d, copied_negatives=%d",
        output_dir,
        len(images),
        excluded_knife,
        copied,
    )
    return {
        "total_coco128": len(images),
        "excluded_knife": excluded_knife,
        "copied_negatives": copied,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download official ari-dasci/OD-WeaponDetection (Pistol + Knife VOC XML) and COCO128 negatives."
    )
    parser.add_argument("--raw-weapons-dir", type=Path, default=DEFAULT_RAW_WEAPONS_DIR)
    parser.add_argument("--negatives-dir", type=Path, default=DEFAULT_NEGATIVES_DIR)
    parser.add_argument("--workers", type=int, default=16, help="Concurrent HTTP workers (default: 16).")
    parser.add_argument("--resume", action="store_true", help="Do not clear raw_weapons/ before downloading.")
    parser.add_argument(
        "--skip-negatives",
        action="store_true",
        help="Keep existing negatives directory untouched.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    weapon_stats = prepare_official_weapons(
        args.raw_weapons_dir.resolve(),
        clean=not args.resume,
        workers=args.workers,
    )
    if not args.skip_negatives:
        prepare_coco128_negatives(args.negatives_dir.resolve())
    else:
        logger.info("Keeping existing negatives directory: %s", args.negatives_dir.resolve())
    logger.info("Done: %s", weapon_stats)


if __name__ == "__main__":
    main()
