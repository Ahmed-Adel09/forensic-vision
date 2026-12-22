#!/usr/bin/env python3
"""Build a real open-source UI/Office icon crop pool for Stage 2 `graphic_icon`.

Fetches permissive ISC/MIT SVG icon packs (Lucide + Bootstrap Icons) into
`ml/.cache/real_icons/`, excludes weapon/blade/cutlery silhouettes, rasterizes
~1,500 diverse icons via Node.js `@resvg/resvg-js` (Windows-native, no libcairo),
composites them onto production-matched backgrounds (~40% neutral-gray (128,128,128),
~25% white, ~20% dark-mode, ~15% colored slide cards), and extracts leakage-free
Stage 2 crops via `ml/build_stage2_crops.py`.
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
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

ML_DIR = Path(__file__).resolve().parent
REPO_ROOT = ML_DIR.parent
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.engine.extractors import ALPHA_COMPOSITE_BG_RGB

logger = logging.getLogger("build_real_icons")

ICON_PACKS: dict[str, dict[str, str]] = {
    "lucide": {
        "license": "ISC",
        "url": "https://github.com/lucide-icons/lucide/archive/refs/heads/main.zip",
        "zip_name": "lucide-main.zip",
        "svg_prefix": "lucide-main/icons/",
    },
    "bootstrap": {
        "license": "MIT",
        "url": "https://github.com/twbs/icons/archive/refs/heads/main.zip",
        "zip_name": "bootstrap-icons-main.zip",
        "svg_prefix": "icons-main/icons/",
    },
}

# Strict weapon/blade/cutlery/combat icon exclusions (case-insensitive substring on stem)
EXCLUDED_ICON_SUBSTRINGS: tuple[str, ...] = (
    "weapon",
    "gun",
    "pistol",
    "revolver",
    "rifle",
    "shotgun",
    "handgun",
    "firearm",
    "knife",
    "knives",
    "blade",
    "sword",
    "dagger",
    "axe",
    "pickaxe",
    "hatchet",
    "machete",
    "bomb",
    "grenade",
    "missile",
    "bullet",
    "ammo",
    "cannon",
    "spear",
    "scythe",
    "trident",
    "scissors",
    "utensil",
    "fork",
    "cutlery",
    "cleaver",
    "scalpel",
    "razor",
    "chainsaw",
    "bayonet",
    "katana",
    "crosshair",
    "skull",
    "explosion",
    "bow-arrow",
    "hammer",
    "wrench",
    "screwdriver",
    "drill",
)

# Exact background palettes matching ml/prepare_v2_dataset.py & production extractors.py
DARK_MODE_BGS: tuple[tuple[int, int, int], ...] = (
    (15, 23, 42),
    (24, 24, 27),
    (30, 41, 59),
    (17, 24, 39),
    (28, 25, 23),
)
COLORED_SLIDE_BGS: tuple[tuple[int, int, int], ...] = (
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
FG_LIGHT_BG_HEX: tuple[str, ...] = (
    "#0f172a",
    "#1e293b",
    "#334155",
    "#2563eb",
    "#0e7490",
    "#16a34a",
    "#d97706",
    "#dc2626",
    "#7c3aed",
    "#475569",
    "#000000",
)
FG_DARK_BG_HEX: tuple[str, ...] = (
    "#f8fafc",
    "#e2e8f0",
    "#38bdf8",
    "#34d399",
    "#fbbf24",
    "#f472b6",
    "#a78bfa",
    "#f87171",
    "#ffffff",
)
CANVAS_PRESETS: tuple[tuple[int, int], ...] = (
    (128, 128),
    (160, 160),
    (192, 192),
    (224, 224),
    (256, 256),
    (320, 240),
    (320, 320),
    (384, 384),
    (400, 300),
    (480, 360),
    (512, 512),
)

NODE_RENDER_SCRIPT = r"""import fs from "node:fs";
import path from "node:path";
import { Resvg } from "@resvg/resvg-js";

const manifestPath = process.argv[2];
if (!manifestPath) {
  console.error("Usage: node render_batch.mjs <jobs.json>");
  process.exit(2);
}

const jobs = JSON.parse(fs.readFileSync(manifestPath, "utf-8"));
let ok = 0;
let failed = 0;

for (const job of jobs) {
  try {
    const svgText = fs.readFileSync(job.svg_path, "utf-8");
    const resvg = new Resvg(svgText, {
      fitTo: { mode: "width", value: job.render_size },
      background: "rgba(0, 0, 0, 0)",
      font: { loadSystemFonts: false },
    });
    const pngData = resvg.render();
    const pngBuf = pngData.asPng();
    fs.mkdirSync(path.dirname(job.out_png), { recursive: true });
    fs.writeFileSync(job.out_png, pngBuf);
    ok += 1;
  } catch (err) {
    failed += 1;
    console.error(`RENDER_ERR ${job.id}: ${err?.message || err}`);
  }
}

console.log(JSON.stringify({ rendered_ok: ok, rendered_failed: failed }));
"""


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _download_cached(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 0:
        logger.info("Using cached archive: %s", dest)
        return dest
    tmp = dest.with_suffix(dest.suffix + ".part")
    logger.info("Downloading %s -> %s", url, dest)
    req = urllib.request.Request(url, headers={"User-Agent": "ForensicVisionIconBuilder/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, tmp.open("wb") as out:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            out.write(chunk)
    tmp.replace(dest)
    return dest


def _ensure_resvg_node_tool(cache_dir: Path) -> Path:
    tool_dir = cache_dir / "node_tools"
    tool_dir.mkdir(parents=True, exist_ok=True)
    pkg_json = tool_dir / "package.json"
    if not pkg_json.is_file():
        pkg_json.write_text(
            json.dumps({"name": "real-icon-renderer", "private": True, "type": "module"}, indent=2),
            encoding="utf-8",
        )
    resvg_pkg = tool_dir / "node_modules" / "@resvg" / "resvg-js"
    if not resvg_pkg.is_dir():
        logger.info("Installing @resvg/resvg-js into %s ...", tool_dir)
        npm_cmd = shutil.which("npm.cmd") or shutil.which("npm")
        if not npm_cmd:
            raise RuntimeError("npm executable not found on PATH; Node.js is required.")
        subprocess.run(
            [npm_cmd, "install", "--no-audit", "--no-fund", "@resvg/resvg-js"],
            cwd=str(tool_dir),
            check=True,
        )
    script_path = tool_dir / "render_batch.mjs"
    script_path.write_text(NODE_RENDER_SCRIPT, encoding="utf-8")
    return script_path


def _is_excluded_icon(stem: str) -> bool:
    low = stem.lower()
    return any(tok in low for tok in EXCLUDED_ICON_SUBSTRINGS)


def _extract_svg_packs(cache_dir: Path) -> dict[str, list[Path]]:
    svgs_by_pack: dict[str, list[Path]] = {}
    excluded_total = 0
    for pack_name, meta in ICON_PACKS.items():
        zip_path = _download_cached(meta["url"], cache_dir / meta["zip_name"])
        extract_dir = cache_dir / "svgs" / pack_name
        if not extract_dir.is_dir() or not any(extract_dir.glob("*.svg")):
            extract_dir.mkdir(parents=True, exist_ok=True)
            prefix = meta["svg_prefix"]
            with zipfile.ZipFile(zip_path, "r") as zf:
                for info in zf.infolist():
                    if info.is_dir():
                        continue
                    if not info.filename.startswith(prefix) or not info.filename.lower().endswith(".svg"):
                        continue
                    rel_name = info.filename[len(prefix):]
                    if "/" in rel_name:
                        continue
                    (extract_dir / rel_name).write_bytes(zf.read(info.filename))

        kept: list[Path] = []
        for svg_file in sorted(extract_dir.glob("*.svg")):
            if _is_excluded_icon(svg_file.stem):
                excluded_total += 1
                continue
            kept.append(svg_file)
        svgs_by_pack[pack_name] = kept
        logger.info(
            "Pack %-10s (%s): %d non-weapon SVGs available",
            pack_name,
            meta["license"],
            len(kept),
        )
    logger.info("Strictly excluded %d weapon/tool/blade SVG icons across packs", excluded_total)
    return svgs_by_pack


def _pick_background(rng: random.Random) -> tuple[str, tuple[int, int, int]]:
    r = rng.random()
    if r < 0.40:
        return "neutral_gray", ALPHA_COMPOSITE_BG_RGB
    if r < 0.65:
        return "white", (255, 255, 255)
    if r < 0.85:
        return "dark_mode", rng.choice(DARK_MODE_BGS)
    return "colored", rng.choice(COLORED_SLIDE_BGS)


def _pick_fg_hex(bg_rgb: tuple[int, int, int], rng: random.Random) -> str:
    luma = 0.299 * bg_rgb[0] + 0.587 * bg_rgb[1] + 0.114 * bg_rgb[2]
    palette = FG_LIGHT_BG_HEX if luma >= 120 else FG_DARK_BG_HEX
    return rng.choice(palette)


def _recolor_svg(svg_text: str, fg_hex: str, pack_name: str, rng: random.Random) -> str:
    # Replace explicit currentColor (case-insensitive)
    out = re.sub(r"currentColor", fg_hex, svg_text, flags=re.IGNORECASE)
    # Vary stroke-width slightly on Lucide outline icons for realism
    if pack_name == "lucide":
        sw = f"{rng.uniform(1.5, 2.5):.2f}"
        out = re.sub(r'stroke-width="[^"]+"', f'stroke-width="{sw}"', out, count=1)
    # Ensure width/height exist cleanly if Bootstrap SVG has 16x16 or viewBox only
    if 'fill="' not in out[:300] and pack_name == "bootstrap":
        out = out.replace("<svg ", f'<svg fill="{fg_hex}" ', 1)
    return out


def _compose_icon_on_canvas(
    glyph_png_path: Path,
    canvas_w: int,
    canvas_h: int,
    bg_bucket: str,
    bg_rgb: tuple[int, int, int],
    rng: random.Random,
) -> tuple[Image.Image, tuple[float, float, float, float]]:
    """Composite transparent RGBA glyph onto background and return (rgb_img, tight_xyxy)."""
    with Image.open(glyph_png_path) as glyph_im:
        glyph_rgba = glyph_im.convert("RGBA")

    gw, gh = glyph_rgba.size
    canvas_rgba = Image.new("RGBA", (canvas_w, canvas_h), (*bg_rgb, 255))

    # ~35% of colored/dark/white slide cards get a subtle rounded UI card badge behind the glyph
    draw_card = bg_bucket in ("colored", "dark_mode", "white") and rng.random() < 0.30
    max_x_off = max(0, canvas_w - gw)
    max_y_off = max(0, canvas_h - gh)
    cx_off = max_x_off // 2
    cy_off = max_y_off // 2
    jx = int(round(rng.uniform(-0.18, 0.18) * max_x_off))
    jy = int(round(rng.uniform(-0.18, 0.18) * max_y_off))
    px = max(0, min(max_x_off, cx_off + jx))
    py = max(0, min(max_y_off, cy_off + jy))

    if draw_card:
        draw = ImageDraw.Draw(canvas_rgba)
        pad = max(6, int(min(gw, gh) * rng.uniform(0.10, 0.22)))
        rx0 = max(2, px - pad)
        ry0 = max(2, py - pad)
        rx1 = min(canvas_w - 3, px + gw + pad)
        ry1 = min(canvas_h - 3, py + gh + pad)
        luma = 0.299 * bg_rgb[0] + 0.587 * bg_rgb[1] + 0.114 * bg_rgb[2]
        if luma >= 120:
            card_fill = (
                max(0, bg_rgb[0] - 14),
                max(0, bg_rgb[1] - 14),
                max(0, bg_rgb[2] - 14),
                255,
            )
            border_col = (
                max(0, bg_rgb[0] - 42),
                max(0, bg_rgb[1] - 42),
                max(0, bg_rgb[2] - 42),
                255,
            )
        else:
            card_fill = (
                min(255, bg_rgb[0] + 18),
                min(255, bg_rgb[1] + 22),
                min(255, bg_rgb[2] + 28),
                255,
            )
            border_col = (
                min(255, bg_rgb[0] + 48),
                min(255, bg_rgb[1] + 54),
                min(255, bg_rgb[2] + 64),
                255,
            )
        draw.rounded_rectangle(
            [rx0, ry0, rx1, ry1],
            radius=max(6, int(min(gw, gh) * 0.15)),
            fill=card_fill,
            outline=border_col,
            width=max(1, min(canvas_w, canvas_h) // 110),
        )

    layer = Image.new("RGBA", (canvas_w, canvas_h), (0, 0, 0, 0))
    layer.paste(glyph_rgba, (px, py))
    composited = Image.alpha_composite(canvas_rgba, layer).convert("RGB")

    # Optional subtle compression/sensor noise on ~12% of images
    if rng.random() < 0.12:
        arr = np.asarray(composited, dtype=np.int16)
        noise_rng = np.random.default_rng(rng.randint(0, 2**31 - 1))
        noise = noise_rng.integers(-5, 6, size=arr.shape, dtype=np.int16)
        composited = Image.fromarray(np.clip(arr + noise, 0, 255).astype(np.uint8), mode="RGB")

    # Compute tight bounding box of the non-transparent glyph + realistic crop jitter
    alpha_bbox = glyph_rgba.getchannel("A").getbbox()
    if alpha_bbox is not None:
        ax0, ay0, ax1, ay1 = alpha_bbox
        bx0 = float(px + ax0)
        by0 = float(py + ay0)
        bx1 = float(px + ax1)
        by1 = float(py + ay1)
    else:
        bx0, by0, bx1, by1 = float(px), float(py), float(px + gw), float(py + gh)

    # Slight realistic box looseness (0% to 12% around glyph) matching Stage 1 detections on icons
    bw = max(16.0, bx1 - bx0)
    bh = max(16.0, by1 - by0)
    expand = rng.uniform(0.0, 0.12)
    bx0 = max(0.0, bx0 - bw * expand)
    by0 = max(0.0, by0 - bh * expand)
    bx1 = min(float(canvas_w), bx1 + bw * expand)
    by1 = min(float(canvas_h), by1 + bh * expand)
    return composited, (bx0, by0, bx1, by1)


def _load_manifest_shas(manifest_csv: Path) -> set[str]:
    if not manifest_csv.is_file():
        return set()
    with manifest_csv.open("r", encoding="utf-8", newline="") as fh:
        return {row["source_sha256"] for row in csv.DictReader(fh) if row.get("source_sha256")}


def build_real_icons(
    count: int = 1500,
    cache_dir: Path = ML_DIR / ".cache" / "real_icons",
    pool_dir: Path = ML_DIR / "stage2_pool_real_icons",
    output_dir: Path = ML_DIR / "stage2_crops_real_icons",
    seed: int = 42,
) -> dict[str, Any]:
    rng = random.Random(seed)
    cache_dir = cache_dir.resolve()
    pool_dir = pool_dir.resolve()
    output_dir = output_dir.resolve()

    render_script = _ensure_resvg_node_tool(cache_dir)
    svgs_by_pack = _extract_svg_packs(cache_dir)

    # Balanced selection across Lucide (outline) and Bootstrap (outline + filled)
    lucide_pool = list(svgs_by_pack.get("lucide", []))
    bs_all = list(svgs_by_pack.get("bootstrap", []))
    bs_filled = [p for p in bs_all if p.stem.endswith("-fill")]
    bs_outline = [p for p in bs_all if not p.stem.endswith("-fill")]

    rng.shuffle(lucide_pool)
    rng.shuffle(bs_filled)
    rng.shuffle(bs_outline)

    # Target ~55% Lucide outline, ~30% Bootstrap filled, ~15% Bootstrap outline
    n_lucide = min(len(lucide_pool), int(round(count * 0.55)))
    n_bs_fill = min(len(bs_filled), int(round(count * 0.30)))
    n_bs_out = min(len(bs_outline), count - n_lucide - n_bs_fill)

    selected: list[tuple[str, str, Path]] = []
    for p in lucide_pool[:n_lucide]:
        selected.append(("lucide", "outline", p))
    for p in bs_filled[:n_bs_fill]:
        selected.append(("bootstrap", "filled", p))
    for p in bs_outline[:n_bs_out]:
        selected.append(("bootstrap", "outline", p))

    # Top up if needed from remaining unused SVGs
    if len(selected) < count:
        used_paths = {p for _, _, p in selected}
        leftovers = [
            (pk, "filled" if p.stem.endswith("-fill") else "outline", p)
            for pk, lst in svgs_by_pack.items()
            for p in lst
            if p not in used_paths
        ]
        rng.shuffle(leftovers)
        selected.extend(leftovers[: count - len(selected)])

    rng.shuffle(selected)
    logger.info("Selected %d distinct real open-source SVG icons for rendering", len(selected))

    # Prepare temporary recolored SVGs & Node.js batch render manifest
    work_tmp = cache_dir / "render_work"
    if work_tmp.exists():
        shutil.rmtree(work_tmp)
    svg_work_dir = work_tmp / "svgs"
    png_work_dir = work_tmp / "pngs"
    svg_work_dir.mkdir(parents=True, exist_ok=True)
    png_work_dir.mkdir(parents=True, exist_ok=True)

    jobs: list[dict[str, Any]] = []
    job_meta: list[dict[str, Any]] = []

    for idx, (pack_name, style, svg_path) in enumerate(selected):
        item_rng = random.Random((seed + 17) * 1_000_003 + idx)
        if item_rng.random() < 0.72:
            cw, ch = item_rng.choice(CANVAS_PRESETS)
        else:
            cw = item_rng.randint(128, 512)
            ch = item_rng.randint(128, 512)

        bg_bucket, bg_rgb = _pick_background(item_rng)
        fg_hex = _pick_fg_hex(bg_rgb, item_rng)
        scale_frac = item_rng.uniform(0.50, 0.86)
        render_size = max(48, int(round(min(cw, ch) * scale_frac)))

        raw_svg = svg_path.read_text(encoding="utf-8", errors="replace")
        recolored_svg = _recolor_svg(raw_svg, fg_hex=fg_hex, pack_name=pack_name, rng=item_rng)

        safe_icon = re.sub(r"[^a-zA-Z0-9_-]+", "_", svg_path.stem).strip("_")[:40] or "icon"
        job_id = f"real_{pack_name}_{safe_icon}_{idx:04d}"
        mod_svg_path = svg_work_dir / f"{job_id}.svg"
        out_png_path = png_work_dir / f"{job_id}.png"
        mod_svg_path.write_text(recolored_svg, encoding="utf-8")

        jobs.append(
            {
                "id": job_id,
                "svg_path": str(mod_svg_path),
                "out_png": str(out_png_path),
                "render_size": render_size,
            }
        )
        job_meta.append(
            {
                "id": job_id,
                "pack": pack_name,
                "style": style,
                "icon_stem": svg_path.stem,
                "canvas_w": cw,
                "canvas_h": ch,
                "bg_bucket": bg_bucket,
                "bg_rgb": bg_rgb,
                "fg_hex": fg_hex,
                "out_png": out_png_path,
                "seed": (seed + 97) * 1_000_003 + idx,
            }
        )

    manifest_json = work_tmp / "render_jobs.json"
    manifest_json.write_text(json.dumps(jobs), encoding="utf-8")

    node_cmd = shutil.which("node.exe") or shutil.which("node")
    if not node_cmd:
        raise RuntimeError("node executable not found on PATH.")
    logger.info("Rasterizing %d SVGs via Node.js @resvg/resvg-js ...", len(jobs))
    proc = subprocess.run(
        [node_cmd, str(render_script), str(manifest_json)],
        cwd=str(cache_dir / "node_tools"),
        capture_output=True,
        text=True,
        check=True,
    )
    logger.info("Node resvg output: %s", proc.stdout.strip())
    if proc.stderr.strip():
        logger.warning("Node resvg stderr (first 500 chars): %s", proc.stderr.strip()[:500])

    # Composite rendered PNGs onto backgrounds and write pool images + YOLO labels
    if pool_dir.exists():
        shutil.rmtree(pool_dir)
    pool_imgs = pool_dir / "images"
    pool_lbls = pool_dir / "labels"
    pool_imgs.mkdir(parents=True, exist_ok=True)
    pool_lbls.mkdir(parents=True, exist_ok=True)

    bg_counts: Counter[str] = Counter()
    pack_counts: Counter[str] = Counter()
    style_counts: Counter[str] = Counter()
    written_pool = 0
    skipped_missing_png = 0

    for meta in job_meta:
        png_path: Path = meta["out_png"]
        if not png_path.is_file():
            skipped_missing_png += 1
            continue
        item_rng = random.Random(meta["seed"])
        rgb_img, (bx0, by0, bx1, by1) = _compose_icon_on_canvas(
            glyph_png_path=png_path,
            canvas_w=meta["canvas_w"],
            canvas_h=meta["canvas_h"],
            bg_bucket=meta["bg_bucket"],
            bg_rgb=meta["bg_rgb"],
            rng=item_rng,
        )
        cw, ch = meta["canvas_w"], meta["canvas_h"]
        bw = (bx1 - bx0) / cw
        bh = (by1 - by0) / ch
        bcx = ((bx0 + bx1) / 2.0) / cw
        bcy = ((by0 + by1) / 2.0) / ch
        if bw <= 0.02 or bh <= 0.02:
            continue

        buf = io.BytesIO()
        if item_rng.random() < 0.70:
            rgb_img.save(buf, format="PNG")
            ext = ".png"
        else:
            rgb_img.save(buf, format="JPEG", quality=item_rng.randint(85, 96))
            ext = ".jpg"

        img_out = pool_imgs / f"{meta['id']}{ext}"
        lbl_out = pool_lbls / f"{meta['id']}.txt"
        img_out.write_bytes(buf.getvalue())
        lbl_out.write_text(f"0 {bcx:.6f} {bcy:.6f} {bw:.6f} {bh:.6f}\n", encoding="utf-8")

        written_pool += 1
        bg_counts[meta["bg_bucket"]] += 1
        pack_counts[meta["pack"]] += 1
        style_counts[meta["style"]] += 1

    # Clean up temporary intermediate SVGs/PNGs inside cache
    shutil.rmtree(work_tmp, ignore_errors=True)
    logger.info("Rendered %d real icons into %s (skipped=%d)", written_pool, pool_dir, skipped_missing_png)

    # Extract leakage-free crops via ml/build_stage2_crops.py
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
        "graphic_icon",
        "--crop-padding",
        "0.10",
        "--min-crop-size",
        "16",
        "--seed",
        str(seed),
        "--output-dir",
        str(output_dir),
    ]
    logger.info("Running build_stage2_crops.py -> %s", output_dir)
    subprocess.run(cmd, check=True)

    summary = json.loads((output_dir / "dataset_summary.json").read_text(encoding="utf-8"))
    assert summary["zero_split_leakage_verified"] is True, "Split leakage detected!"

    # Verify zero SHA-256 overlap with synthetic icons, positives, and demo_images
    new_shas = _load_manifest_shas(output_dir / "crop_manifest.csv")
    synth_shas = _load_manifest_shas(ML_DIR / "stage2_crops_icons" / "crop_manifest.csv")
    pos_shas = _load_manifest_shas(ML_DIR / "stage2_crops_pos" / "crop_manifest.csv")
    demo_dir = REPO_ROOT / "backend" / "tests" / "fixtures" / "demo_images"
    demo_shas = {_sha256_file(p) for p in demo_dir.glob("*") if p.is_file()} if demo_dir.is_dir() else set()

    ov_synth = len(new_shas & synth_shas)
    ov_pos = len(new_shas & pos_shas)
    ov_demo = len(new_shas & demo_shas)
    assert ov_synth == 0, f"Overlap with stage2_crops_icons: {ov_synth}"
    assert ov_pos == 0, f"Overlap with stage2_crops_pos: {ov_pos}"
    assert ov_demo == 0, f"Overlap with demo_images: {ov_demo}"

    report = {
        "pool_dir": str(pool_dir),
        "output_dir": str(output_dir),
        "rendered_pool_images": written_pool,
        "skipped_missing_png": skipped_missing_png,
        "pack_counts": dict(sorted(pack_counts.items())),
        "style_counts": dict(sorted(style_counts.items())),
        "background_counts": dict(sorted(bg_counts.items())),
        "background_percentages": {
            k: round(100.0 * v / max(written_pool, 1), 2) for k, v in sorted(bg_counts.items())
        },
        "overlap_with_stage2_crops_icons": ov_synth,
        "overlap_with_stage2_crops_pos": ov_pos,
        "overlap_with_demo_images": ov_demo,
        "crop_dataset_summary": summary,
    }
    (output_dir / "real_icons_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build real open-source UI icon Stage 2 crops (Lucide ISC + Bootstrap Icons MIT)."
    )
    parser.add_argument("--count", type=int, default=1500, help="Target number of real icons (default: 1500).")
    parser.add_argument("--cache-dir", type=Path, default=ML_DIR / ".cache" / "real_icons")
    parser.add_argument("--pool-dir", type=Path, default=ML_DIR / "stage2_pool_real_icons")
    parser.add_argument("--output-dir", type=Path, default=ML_DIR / "stage2_crops_real_icons")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%H:%M:%S",
    )
    args = parse_args()
    report = build_real_icons(
        count=args.count,
        cache_dir=args.cache_dir,
        pool_dir=args.pool_dir,
        output_dir=args.output_dir,
        seed=args.seed,
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
