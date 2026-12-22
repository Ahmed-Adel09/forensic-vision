"""Regression tests for OOXML container mismatch, RGBA alpha compositing, and dimension filtering."""

from __future__ import annotations

import io
import json
import shutil
import sqlite3
import zipfile
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from app.config import Settings
from app.db.database import DatabaseManager
from app.engine.extractors import ALPHA_COMPOSITE_BG_RGB, decode_image_with_metadata
from app.engine.ingest import (
    OFFICE_ZIP_EXTENSIONS,
    is_extension_mismatch,
    is_office_zip_extension,
    normalize_extension,
)
from app.main import create_app
from tests.test_e2e_pipeline import FIXTURES_DIR, MODEL_PATH, _wait_for_case_terminal


def _make_transparent_rgba_png(size: tuple[int, int] = (96, 96)) -> bytes:
    """Create an RGBA PNG with (0,0,0,0) transparent border and an opaque bright center square."""
    w, h = size
    arr = np.zeros((h, w, 4), dtype=np.uint8)  # Fully transparent pure-black RGB (0,0,0,0)
    arr[h // 4 : (3 * h) // 4, w // 4 : (3 * w) // 4] = [240, 230, 220, 255]
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGBA").save(buf, format="PNG")
    return buf.getvalue()


def _make_la_png(size: tuple[int, int] = (64, 64)) -> bytes:
    """Create a grayscale+alpha (LA) PNG with transparent (0, 0) border."""
    w, h = size
    arr = np.zeros((h, w, 2), dtype=np.uint8)
    arr[16:48, 16:48] = [200, 255]
    buf = io.BytesIO()
    Image.fromarray(arr, mode="LA").save(buf, format="PNG")
    return buf.getvalue()


def _make_palette_transparent_png(size: tuple[int, int] = (64, 64)) -> bytes:
    """Create an indexed-palette PNG ('P' mode) with transparency index 0 (black)."""
    img = Image.new("P", size, color=0)
    palette = [0, 0, 0, 250, 250, 250] + [0] * (256 * 3 - 6)
    img.putpalette(palette)
    for y in range(16, 48):
        for x in range(16, 48):
            img.putpixel((x, y), 1)
    buf = io.BytesIO()
    img.save(buf, format="PNG", transparency=0)
    return buf.getvalue()


# ----------------------------------------------------------------------
# 1. Normalization & OOXML ZIP-based extension mismatch rules
# ----------------------------------------------------------------------


def test_extension_normalization_and_ooxml_containers() -> None:
    """Normalize extensions cleanly and allow valid OOXML ZIP containers while catching disguises."""
    assert normalize_extension(".PNG") == "png"
    assert normalize_extension("  .JPeG ") == "jpeg"
    assert normalize_extension("tif") == "tif"
    assert normalize_extension("") == ""

    # Common image aliases must not mismatch
    assert is_extension_mismatch(".png", "image/png") is False
    assert is_extension_mismatch("PNG", "image/png") is False
    assert is_extension_mismatch(".jpg", "image/jpeg") is False
    assert is_extension_mismatch(".JPEG", "image/jpeg") is False
    assert is_extension_mismatch(".tif", "image/tiff") is False
    assert is_extension_mismatch(".TIFF", "image/tiff") is False

    # OOXML / OpenDocument / JAR / EPUB containers carry ZIP magic legitimately
    for ext in ("pptx", "docx", "xlsx", "odt", "ods", "odp", "epub", "jar"):
        assert ext in OFFICE_ZIP_EXTENSIONS
        assert is_office_zip_extension(f".{ext}") is True
        assert is_extension_mismatch(f".{ext}", "application/zip") is False
        assert is_extension_mismatch(f".{ext.upper()}", "application/zip") is False

    # True disguises MUST still be flagged
    assert is_extension_mismatch(".pptx", "image/jpeg") is True
    assert is_extension_mismatch(".docx", "image/png") is True
    assert is_extension_mismatch(".txt", "image/jpeg") is True
    assert is_extension_mismatch(".txt", "application/zip") is True
    assert is_extension_mismatch(".dat", "application/zip") is True


# ----------------------------------------------------------------------
# 2. Transparent RGBA / LA / Palette PNG alpha compositing
# ----------------------------------------------------------------------


def test_transparent_png_compositing_avoids_black_silhouette() -> None:
    """Transparent pixels (0,0,0,0) composite onto neutral gray rather than solid black."""
    rgba_bytes = _make_transparent_rgba_png((96, 96))
    decoded = decode_image_with_metadata(rgba_bytes)

    assert decoded.width == 96
    assert decoded.height == 96
    assert decoded.source_mode == "RGBA"
    assert decoded.has_alpha is True
    assert decoded.image_rgb.shape == (96, 96, 3)

    # Corner pixel was fully transparent (0,0,0,0) -> must composite to ALPHA_COMPOSITE_BG_RGB
    assert tuple(int(c) for c in decoded.image_rgb[0, 0]) == ALPHA_COMPOSITE_BG_RGB
    # Center opaque pixel must remain intact
    assert tuple(int(c) for c in decoded.image_rgb[48, 48]) == (240, 230, 220)

    # Also verify LA and palette-with-transparency PNG modes
    la_decoded = decode_image_with_metadata(_make_la_png((64, 64)))
    assert la_decoded.has_alpha is True
    assert tuple(int(c) for c in la_decoded.image_rgb[0, 0]) == ALPHA_COMPOSITE_BG_RGB
    assert tuple(int(c) for c in la_decoded.image_rgb[32, 32]) == (200, 200, 200)

    pal_decoded = decode_image_with_metadata(_make_palette_transparent_png((64, 64)))
    assert pal_decoded.has_alpha is True
    assert tuple(int(c) for c in pal_decoded.image_rgb[0, 0]) == ALPHA_COMPOSITE_BG_RGB
    assert tuple(int(c) for c in pal_decoded.image_rgb[32, 32]) == (250, 250, 250)


# ----------------------------------------------------------------------
# 3. End-to-end PPTX container vs member mismatch isolation
# ----------------------------------------------------------------------


def test_pptx_container_and_member_mismatch_isolation(tmp_path: Path) -> None:
    """Verify valid .pptx/icon.png is clean while fake.pptx and ppt/media/icon.txt flag mismatch."""
    evidence_dir = tmp_path / "office_evidence"
    evidence_dir.mkdir(parents=True, exist_ok=True)

    # A. Valid PowerPoint (.pptx) containing a valid PNG icon AND a disguised JPEG named icon.txt
    deck_pptx = evidence_dir / "presentation.pptx"
    with zipfile.ZipFile(deck_pptx, mode="w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr("ppt/media/icon.png", _make_transparent_rgba_png((256, 256)))
        zf.write(FIXTURES_DIR / "pistol_00125.jpg", arcname="ppt/media/icon.txt")
        zf.writestr("[Content_Types].xml", "<Types></Types>")

    # B. Disguised JPEG renamed to fake.pptx (outer file is NOT a ZIP!)
    fake_pptx = evidence_dir / "fake.pptx"
    shutil.copy2(FIXTURES_DIR / "pistol_00486.jpg", fake_pptx)

    # C. Disguised ZIP container (.dat) holding a valid PNG member
    disguised_zip = evidence_dir / "hidden_bundle.dat"
    with zipfile.ZipFile(disguised_zip, mode="w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr("photos/valid.png", _make_transparent_rgba_png((160, 160)))

    db_file = tmp_path / "cases" / "office_test.db"
    settings = Settings(
        cases_dir=tmp_path / "cases",
        database_url=f"sqlite:///{db_file.as_posix()}",
        default_model_path=MODEL_PATH,
        scan_workers=2,
        scan_queue_size=8,
    )
    with TestClient(create_app(settings)) as client:
        resp = client.post(
            "/api/cases",
            json={
                "name": "OOXML Container & Mismatch Verification",
                "investigator": "Det. Forensics",
                "target_path": str(evidence_dir),
                "confidence_threshold": 0.35,
            },
        )
        assert resp.status_code == 201
        case_id = resp.json()["id"]

        assert client.post(f"/api/cases/{case_id}/scan/start").status_code == 200
        done = _wait_for_case_terminal(client, case_id)
        assert done["status"] == "completed"
        assert done["total_files_scanned"] == 4

        items = client.get(
            f"/api/cases/{case_id}/evidence", params={"page": 1, "page_size": 50}
        ).json()["items"]
        by_key = {
            (Path(it["source_path"]).name, it["archive_member"]): it for it in items
        }

        # 1) Valid .pptx -> valid ppt/media/icon.png: ZERO mismatch on container or member
        pptx_png = by_key[("presentation.pptx", "ppt/media/icon.png")]
        assert pptx_png["detected_mime"] == "image/png"
        assert pptx_png["file_extension"] == ".png"
        assert pptx_png["extension_mismatch"] is False
        assert pptx_png["image_width"] == 256
        assert pptx_png["image_height"] == 256
        assert pptx_png["has_alpha"] is True
        pptx_png_meta = json.loads(pptx_png["exif_json"])
        assert pptx_png_meta["container_kind"] == "office"
        assert pptx_png_meta["container_extension"] == ".pptx"
        assert pptx_png_meta["container_extension_mismatch"] is False

        # 2) Valid .pptx -> disguised JPEG named ppt/media/icon.txt: member mismatch MUST be True
        pptx_txt = by_key[("presentation.pptx", "ppt/media/icon.txt")]
        assert pptx_txt["detected_mime"] == "image/jpeg"
        assert pptx_txt["file_extension"] == ".txt"
        assert pptx_txt["extension_mismatch"] is True
        assert pptx_txt["has_alpha"] is False
        pptx_txt_meta = json.loads(pptx_txt["exif_json"])
        assert pptx_txt_meta["container_extension_mismatch"] is False
        assert any(d["stage1_class"] == "handgun" for d in pptx_txt["detections"])

        # 3) JPEG renamed to fake.pptx: top-level image with extension_mismatch=True
        fake_item = by_key[("fake.pptx", None)]
        assert fake_item["media_type"] == "image"
        assert fake_item["detected_mime"] == "image/jpeg"
        assert fake_item["file_extension"] == ".pptx"
        assert fake_item["extension_mismatch"] is True
        assert any(d["stage1_class"] == "handgun" for d in fake_item["detections"])

        # 4) Disguised ZIP (.dat) -> valid photos/valid.png:
        #    member extension_mismatch stays False, container_extension_mismatch explicitly True
        dat_png = by_key[("hidden_bundle.dat", "photos/valid.png")]
        assert dat_png["detected_mime"] == "image/png"
        assert dat_png["file_extension"] == ".png"
        assert dat_png["extension_mismatch"] is False
        dat_meta = json.loads(dat_png["exif_json"])
        assert dat_meta["container_kind"] == "zip"
        assert dat_meta["container_extension"] == ".dat"
        assert dat_meta["container_extension_mismatch"] is True


# ----------------------------------------------------------------------
# 4. MIN_SCAN_DIMENSION control & min_dimension API filter + legacy DB migration
# ----------------------------------------------------------------------


def test_min_scan_dimension_and_query_filter(tmp_path: Path) -> None:
    """Verify min_scan_dimension suppresses tiny icons while preserving real photos, plus API filter."""
    evidence_dir = tmp_path / "dim_evidence"
    evidence_dir.mkdir(parents=True, exist_ok=True)

    # Tiny 64x64 resized copy of pistol image
    with Image.open(FIXTURES_DIR / "pistol_00125.jpg") as src:
        src.resize((64, 64)).save(evidence_dir / "tiny_icon_64.png", format="PNG")
    # Standard full-size pistol image (450x253)
    shutil.copy2(FIXTURES_DIR / "pistol_00125.jpg", evidence_dir / "full_photo.jpg")

    db_file = tmp_path / "cases" / "dim_test.db"
    settings = Settings(
        cases_dir=tmp_path / "cases",
        database_url=f"sqlite:///{db_file.as_posix()}",
        default_model_path=MODEL_PATH,
    )
    with TestClient(create_app(settings)) as client:
        resp = client.post(
            "/api/cases",
            json={
                "name": "Min Dimension Filter Test",
                "investigator": "Analyst",
                "target_path": str(evidence_dir),
                "confidence_threshold": 0.35,
                "min_scan_dimension": 128,
            },
        )
        assert resp.status_code == 201
        case_data = resp.json()
        assert case_data["min_scan_dimension"] == 128
        case_id = case_data["id"]

        assert client.post(f"/api/cases/{case_id}/scan/start").status_code == 200
        done = _wait_for_case_terminal(client, case_id)
        assert done["status"] == "completed"
        assert done["total_files_scanned"] == 2

        all_items = client.get(
            f"/api/cases/{case_id}/evidence", params={"page": 1, "page_size": 50}
        ).json()["items"]
        by_name = {Path(it["source_path"]).name: it for it in all_items}

        tiny = by_name["tiny_icon_64.png"]
        assert tiny["image_width"] == 64
        assert tiny["image_height"] == 64
        assert tiny["detections"] == []
        assert "below_min_scan_dimension" in (tiny["exif_json"] or "")

        full = by_name["full_photo.jpg"]
        assert full["image_width"] == 450
        assert full["image_height"] == 253
        assert any(d["stage1_class"] == "handgun" for d in full["detections"])

        # API min_dimension filter hides tiny_icon_64.png and keeps full_photo.jpg
        filtered = client.get(
            f"/api/cases/{case_id}/evidence", params={"min_dimension": 128}
        ).json()
        assert filtered["total"] == 1
        assert Path(filtered["items"][0]["source_path"]).name == "full_photo.jpg"


def test_sqlite_additive_migration_handles_legacy_db(tmp_path: Path) -> None:
    """Pre-existing Phase 1/2 SQLite databases cleanly receive new columns on init_db()."""
    legacy_db = tmp_path / "legacy.db"
    conn = sqlite3.connect(legacy_db)
    try:
        conn.executescript(
            """
            CREATE TABLE cases (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name VARCHAR(255) NOT NULL,
                investigator VARCHAR(255) NOT NULL,
                target_path TEXT NOT NULL,
                model_path TEXT NOT NULL,
                model_sha256 VARCHAR(64) NOT NULL,
                provider VARCHAR(64) NOT NULL,
                confidence_threshold FLOAT NOT NULL,
                status VARCHAR(32) NOT NULL,
                total_files_scanned INTEGER NOT NULL,
                total_flagged INTEGER NOT NULL,
                created_at DATETIME NOT NULL,
                completed_at DATETIME
            );
            CREATE TABLE evidence_items (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                case_id INTEGER NOT NULL,
                source_path TEXT NOT NULL,
                archive_member TEXT,
                media_type VARCHAR(32) NOT NULL,
                detected_mime VARCHAR(128) NOT NULL,
                file_extension VARCHAR(32) NOT NULL,
                extension_mismatch BOOLEAN NOT NULL,
                sha256 VARCHAR(64) NOT NULL,
                file_size_bytes INTEGER NOT NULL,
                frame_timestamp_ms INTEGER,
                exif_json TEXT,
                scanned_at DATETIME NOT NULL
            );
            """
        )
        conn.commit()
    finally:
        conn.close()

    dm = DatabaseManager(f"sqlite:///{legacy_db.as_posix()}")
    dm.init_db()
    dm.dispose()

    conn = sqlite3.connect(legacy_db)
    try:
        case_cols = {r[1] for r in conn.execute("PRAGMA table_info(cases)").fetchall()}
        ev_cols = {r[1] for r in conn.execute("PRAGMA table_info(evidence_items)").fetchall()}
        assert "min_scan_dimension" in case_cols
        assert {"image_width", "image_height", "has_alpha"}.issubset(ev_cols)
    finally:
        conn.close()
