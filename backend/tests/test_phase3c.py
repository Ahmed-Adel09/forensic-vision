"""Phase 3C tests: dHash clustering, tar/7z & zip-bomb hardening, cross-case search, case delete, and disk images."""

from __future__ import annotations

import io
import json
import shutil
import struct
import tarfile
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageEnhance
from sqlalchemy import func, select

from app.config import Settings
from app.db.models import AuditLog, Case, Detection, EvidenceItem
from app.engine import disk_image as disk_image_mod
from app.engine.dedup import compute_dhash, hamming_distance
from app.engine.hashing import sha256_file
from app.main import create_app
from tests.test_e2e_pipeline import FIXTURES_DIR, MODEL_PATH, _snapshot_directory, _wait_for_case_terminal


def _create_minimal_fat12_dd(dest_dd: Path, filename_8_3: bytes, file_data: bytes) -> Path:
    """Create a valid minimal single-filesystem FAT12 raw disk image (.dd) holding one file."""
    assert len(filename_8_3) == 11, "FAT 8.3 name must be exactly 11 ASCII bytes"
    sector_size = 512
    sectors_per_cluster = 1
    reserved_sectors = 1
    num_fats = 2
    root_entries = 16
    root_dir_sectors = (root_entries * 32) // sector_size  # 1
    sectors_per_fat = 1
    total_sectors = max(256, reserved_sectors + num_fats * sectors_per_fat + root_dir_sectors + (len(file_data) // sector_size) + 16)

    img = bytearray(total_sectors * sector_size)

    # Boot sector (BPB) for FAT12
    img[0:3] = b"\xEB\x3C\x90"
    img[3:11] = b"MSDOS5.0"
    struct.pack_into("<H", img, 11, sector_size)
    img[13] = sectors_per_cluster
    struct.pack_into("<H", img, 14, reserved_sectors)
    img[16] = num_fats
    struct.pack_into("<H", img, 17, root_entries)
    struct.pack_into("<H", img, 19, total_sectors)
    img[21] = 0xF8  # media descriptor
    struct.pack_into("<H", img, 22, sectors_per_fat)
    struct.pack_into("<H", img, 24, 32)  # sectors per track
    struct.pack_into("<H", img, 26, 1)   # heads
    img[38] = 0x29  # extended boot signature
    img[43:54] = b"FORENSICDD "
    img[54:62] = b"FAT12   "
    img[510:512] = b"\x55\xAA"

    # Build FAT12 cluster chain starting at cluster 2
    num_clusters = max(1, (len(file_data) + sector_size - 1) // sector_size)
    fat = bytearray(sectors_per_fat * sector_size)

    def _set_fat12(cluster: int, value: int) -> None:
        offset = (cluster * 3) // 2
        if cluster % 2 == 0:
            fat[offset] = value & 0xFF
            fat[offset + 1] = (fat[offset + 1] & 0xF0) | ((value >> 8) & 0x0F)
        else:
            fat[offset] = (fat[offset] & 0x0F) | ((value << 4) & 0xF0)
            fat[offset + 1] = (value >> 4) & 0xFF

    _set_fat12(0, 0xFF8)
    _set_fat12(1, 0xFFF)
    for i in range(num_clusters):
        c = 2 + i
        _set_fat12(c, 0xFFF if i == num_clusters - 1 else c + 1)

    fat1_off = reserved_sectors * sector_size
    fat2_off = (reserved_sectors + sectors_per_fat) * sector_size
    img[fat1_off : fat1_off + len(fat)] = fat
    img[fat2_off : fat2_off + len(fat)] = fat

    # Root directory entry for the file
    root_off = (reserved_sectors + num_fats * sectors_per_fat) * sector_size
    entry = bytearray(32)
    entry[0:11] = filename_8_3
    entry[11] = 0x20  # archive attribute (regular file)
    struct.pack_into("<H", entry, 26, 2)  # starting cluster = 2
    struct.pack_into("<I", entry, 28, len(file_data))
    img[root_off : root_off + 32] = entry

    # Data area starts immediately after root directory (cluster 2)
    data_off = root_off + root_dir_sectors * sector_size
    img[data_off : data_off + len(file_data)] = file_data

    dest_dd.write_bytes(bytes(img))
    return dest_dd


# ----------------------------------------------------------------------
# 1. Perceptual dHash clustering, collapse_duplicates & bulk cluster review
# ----------------------------------------------------------------------


def test_dhash_burst_dedup_collapse_and_cluster_review(tmp_path: Path) -> None:
    """Near-identical burst variants share a cluster_id, collapse cleanly, and bulk-review atomically."""
    ev_dir = tmp_path / "burst_drive"
    ev_dir.mkdir(parents=True)

    # 3 visually near-identical variants of pistol_00125.jpg (original, JPEG q=75, +5% brightness)
    orig_pistol = ev_dir / "burst_01_orig.jpg"
    shutil.copy2(FIXTURES_DIR / "pistol_00125.jpg", orig_pistol)

    with Image.open(FIXTURES_DIR / "pistol_00125.jpg") as im:
        rgb = im.convert("RGB")
        rgb.save(ev_dir / "burst_02_reencode.jpg", format="JPEG", quality=75)
        bright = ImageEnhance.Brightness(rgb).enhance(1.05)
        bright.save(ev_dir / "burst_03_bright.jpg", format="JPEG", quality=90)

        h1 = compute_dhash(np.asarray(rgb, dtype=np.uint8))
        h3 = compute_dhash(np.asarray(bright, dtype=np.uint8))
        assert len(h1) == 16 and hamming_distance(h1, h3) <= 6

    # 1 visually distinct knife image
    shutil.copy2(FIXTURES_DIR / "knife_00339.jpg", ev_dir / "distinct_knife.jpg")

    db_file = tmp_path / "cases" / "dedup.db"
    settings = Settings(
        cases_dir=tmp_path / "cases",
        database_url=f"sqlite:///{db_file.as_posix()}",
        default_model_path=MODEL_PATH,
        dedup_enabled=True,
        dedup_hamming_threshold=6,
    )
    with TestClient(create_app(settings)) as client:
        case_id = client.post(
            "/api/cases",
            json={
                "name": "Burst Dedup & Cluster Review",
                "investigator": "Det. Cluster",
                "target_path": str(ev_dir),
                "confidence_threshold": 0.35,
            },
        ).json()["id"]

        assert client.post(f"/api/cases/{case_id}/scan/start").status_code == 200
        done = _wait_for_case_terminal(client, case_id)
        assert done["status"] == "completed"
        assert done["total_files_scanned"] == 4

        expanded = client.get(
            f"/api/cases/{case_id}/evidence",
            params={"flagged_only": True, "collapse_duplicates": False},
        ).json()
        assert expanded["total"] == 4

        pistol_items = [
            it for it in expanded["items"] if Path(it["source_path"]).name.startswith("burst_")
        ]
        knife_items = [
            it for it in expanded["items"] if Path(it["source_path"]).name == "distinct_knife.jpg"
        ]
        assert len(pistol_items) == 3 and len(knife_items) == 1

        # All 3 burst variants share one cluster_id distinct from knife
        pistol_clusters = {it["cluster_id"] for it in pistol_items}
        assert len(pistol_clusters) == 1
        pistol_cluster_id = next(iter(pistol_clusters))
        assert pistol_cluster_id is not None
        assert knife_items[0]["cluster_id"] != pistol_cluster_id
        assert all(it["cluster_size"] == 3 for it in pistol_items)
        assert all(it["cluster_flagged_count"] == 3 for it in pistol_items)

        # collapse_duplicates=true returns 2 representatives (1 pistol burst + 1 knife)
        collapsed = client.get(
            f"/api/cases/{case_id}/evidence",
            params={"flagged_only": True, "collapse_duplicates": True},
        ).json()
        assert collapsed["total"] == 2
        rep_by_cid = {it["cluster_id"]: it for it in collapsed["items"]}
        assert rep_by_cid[pistol_cluster_id]["cluster_size"] == 3
        assert rep_by_cid[pistol_cluster_id]["cluster_flagged_count"] == 3

        # Bulk review cluster atomically
        bulk_resp = client.patch(
            f"/api/cases/{case_id}/clusters/{pistol_cluster_id}/review",
            json={
                "review_status": "confirmed",
                "analyst_notes": "Confirmed burst of 3 handgun frames",
            },
        )
        assert bulk_resp.status_code == 200, bulk_resp.text
        bulk_data = bulk_resp.json()
        assert bulk_data["updated_count"] >= 3
        assert len(bulk_data["affected_detection_ids"]) == bulk_data["updated_count"]
        assert all(d["review_status"] == "confirmed" for d in bulk_data["detections"])

        # Knife cluster remains pending
        refreshed = client.get(
            f"/api/cases/{case_id}/evidence", params={"flagged_only": True}
        ).json()["items"]
        refreshed_knife = next(
            it for it in refreshed if Path(it["source_path"]).name == "distinct_knife.jpg"
        )
        assert all(d["review_status"] == "pending" for d in refreshed_knife["detections"])

        # Single immutable cluster_review audit log entry listing all affected detection IDs
        logs = client.get(f"/api/cases/{case_id}/audit-logs").json()
        cluster_logs = [l for l in logs if l["event_type"] == "cluster_review"]
        assert len(cluster_logs) == 1
        log_details = json.loads(cluster_logs[0]["details_json"])
        assert log_details["cluster_id"] == pistol_cluster_id
        assert log_details["review_status"] == "confirmed"
        assert set(log_details["affected_detection_ids"]) == set(
            bulk_data["affected_detection_ids"]
        )


# ----------------------------------------------------------------------
# 2. Expanded containers (.tar.gz, .7z), path traversal, and zip-bomb hardening
# ----------------------------------------------------------------------


def test_tar_7z_and_zip_bomb_safety_hardening(tmp_path: Path) -> None:
    """Verify .tar.gz & .7z ingestion, path sanitization, and zip-bomb / size / depth safety skips."""
    ev_dir = tmp_path / "containers_drive"
    ev_dir.mkdir(parents=True)

    pistol_bytes = (FIXTURES_DIR / "pistol_00125.jpg").read_bytes()
    knife_bytes = (FIXTURES_DIR / "knife_00339.jpg").read_bytes()

    # A. .tar.gz with normal image + path-traversal member path
    targz_path = ev_dir / "evidence.tar.gz"
    with tarfile.open(targz_path, mode="w:gz") as tf:
        info1 = tarfile.TarInfo(name="photos/tar_pistol.jpg")
        info1.size = len(pistol_bytes)
        tf.addfile(info1, io.BytesIO(pistol_bytes))

        info2 = tarfile.TarInfo(name="../../escaped/tar_knife.jpg")
        info2.size = len(knife_bytes)
        tf.addfile(info2, io.BytesIO(knife_bytes))

    # B. .7z archive (py7zr installed)
    has_py7zr = False
    try:
        import py7zr

        has_py7zr = True
        sevenz_path = ev_dir / "evidence.7z"
        with py7zr.SevenZipFile(sevenz_path, mode="w") as z7:
            z7.writestr(pistol_bytes, "docs/sevenz_pistol.jpg")
    except ImportError:
        pass

    # C. Synthetic high-compression zip bomb (2 MB of zeros -> ~2 KB compressed -> ratio ~1000:1)
    bomb_zip = ev_dir / "zip_bomb.zip"
    with zipfile.ZipFile(bomb_zip, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("zeros_bomb.bin", b"\x00" * (2 * 1024 * 1024))

    # D. Oversized stored member (500 KB > 400 KB test cap, ratio 1:1)
    oversized_zip = ev_dir / "oversized.zip"
    with zipfile.ZipFile(oversized_zip, mode="w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr("huge_uncompressed.bin", b"A" * (500 * 1024))

    # E. Nested archive exceeding max_depth=2 (depth 1 -> depth 2 -> depth 3 skipped)
    innermost_buf = io.BytesIO()
    with zipfile.ZipFile(innermost_buf, mode="w", compression=zipfile.ZIP_STORED) as z3:
        z3.writestr("too_deep.jpg", pistol_bytes)
    middle_buf = io.BytesIO()
    with zipfile.ZipFile(middle_buf, mode="w", compression=zipfile.ZIP_STORED) as z2:
        z2.writestr("level3.zip", innermost_buf.getvalue())
    nested_zip = ev_dir / "nested_depth3.zip"
    with zipfile.ZipFile(nested_zip, mode="w", compression=zipfile.ZIP_STORED) as z1:
        z1.writestr("level2.zip", middle_buf.getvalue())

    pre_snapshot = _snapshot_directory(ev_dir)

    db_file = tmp_path / "cases" / "containers.db"
    settings = Settings(
        cases_dir=tmp_path / "cases",
        database_url=f"sqlite:///{db_file.as_posix()}",
        default_model_path=MODEL_PATH,
        archive_max_member_bytes=400 * 1024,
        archive_max_total_bytes=2 * 1024 * 1024,
        archive_max_compression_ratio=100.0,
        archive_max_depth=2,
    )

    with TestClient(create_app(settings)) as client:
        case_id = client.post(
            "/api/cases",
            json={
                "name": "Containers & Zip-Bomb Hardening",
                "investigator": "Det. Archive",
                "target_path": str(ev_dir),
                "confidence_threshold": 0.35,
            },
        ).json()["id"]

        assert client.post(f"/api/cases/{case_id}/scan/start").status_code == 200
        done = _wait_for_case_terminal(client, case_id)
        assert done["status"] == "completed"

        items = client.get(
            f"/api/cases/{case_id}/evidence", params={"page": 1, "page_size": 100}
        ).json()["items"]

        # .tar.gz weapons detected & traversal path sanitized cleanly
        tar_items = [it for it in items if Path(it["source_path"]).name == "evidence.tar.gz"]
        assert len(tar_items) == 2
        tar_members = {it["archive_member"]: it for it in tar_items}
        assert "photos/tar_pistol.jpg" in tar_members
        assert "escaped/tar_knife.jpg" in tar_members
        assert all(".." not in (it["archive_member"] or "") for it in tar_items)
        assert any(d["stage1_class"] == "handgun" for d in tar_members["photos/tar_pistol.jpg"]["detections"])
        assert any(d["stage1_class"] == "bladed_weapon" for d in tar_members["escaped/tar_knife.jpg"]["detections"])

        # Preview endpoint renders tar.gz (including sanitized path traversal member) on-the-fly
        for tar_it in tar_items:
            prev = client.get(f"/api/evidence/{tar_it['id']}/preview")
            assert prev.status_code == 200 and prev.content[:3] == b"\xff\xd8\xff"

        # .7z weapon detected + preview works when py7zr installed
        if has_py7zr:
            z7_items = [it for it in items if Path(it["source_path"]).name == "evidence.7z"]
            assert len(z7_items) == 1
            assert z7_items[0]["archive_member"] == "docs/sevenz_pistol.jpg"
            assert any(d["stage1_class"] == "handgun" for d in z7_items[0]["detections"])
            prev7 = client.get(f"/api/evidence/{z7_items[0]['id']}/preview")
            assert prev7.status_code == 200 and prev7.content[:3] == b"\xff\xd8\xff"

        # Audit logs MUST explicitly record every archive_safety_skip reason
        logs = client.get(f"/api/cases/{case_id}/audit-logs").json()
        skip_reasons = {
            json.loads(l["details_json"])["reason"]
            for l in logs
            if l["event_type"] == "archive_safety_skip"
        }
        assert "compression_ratio_exceeded" in skip_reasons
        assert "max_member_bytes_exceeded" in skip_reasons
        assert "max_depth_exceeded" in skip_reasons

    # Strict read-only invariant preserved
    assert _snapshot_directory(ev_dir) == pre_snapshot


# ----------------------------------------------------------------------
# 3. Cross-case SHA-256 / dHash search, /cross-case-matches, PATCH & DELETE case
# ----------------------------------------------------------------------


def test_cross_case_hash_intelligence_and_case_management(tmp_path: Path) -> None:
    """Verify cross-case SHA-256 & dHash search, cross-case-matches, case rename, and delete 409 guard."""
    dir_a = tmp_path / "case_a_drive"
    dir_b = tmp_path / "case_b_drive"
    dir_a.mkdir()
    dir_b.mkdir()

    pistol_a = dir_a / "exhibit_a.jpg"
    shutil.copy2(FIXTURES_DIR / "pistol_00125.jpg", pistol_a)
    expected_sha = sha256_file(pistol_a)

    # Case B has an exact SHA-256 copy AND a slightly brightened re-encoded copy (different SHA, similar dHash)
    shutil.copy2(FIXTURES_DIR / "pistol_00125.jpg", dir_b / "exhibit_b_exact.jpg")
    with Image.open(FIXTURES_DIR / "pistol_00125.jpg") as im:
        ImageEnhance.Brightness(im.convert("RGB")).enhance(1.04).save(
            dir_b / "exhibit_b_similar.jpg", format="JPEG", quality=82
        )

    db_file = tmp_path / "cases" / "cross_case.db"
    settings = Settings(
        cases_dir=tmp_path / "cases",
        database_url=f"sqlite:///{db_file.as_posix()}",
        default_model_path=MODEL_PATH,
    )
    app = create_app(settings)

    with TestClient(app) as client:
        cid_a = client.post(
            "/api/cases",
            json={
                "name": "Case Alpha",
                "investigator": "Det. One",
                "target_path": str(dir_a),
            },
        ).json()["id"]
        cid_b = client.post(
            "/api/cases",
            json={
                "name": "Case Beta",
                "investigator": "Det. Two",
                "target_path": str(dir_b),
            },
        ).json()["id"]

        client.post(f"/api/cases/{cid_a}/scan/start")
        client.post(f"/api/cases/{cid_b}/scan/start")
        assert _wait_for_case_terminal(client, cid_a)["status"] == "completed"
        assert _wait_for_case_terminal(client, cid_b)["status"] == "completed"

        item_a = client.get(f"/api/cases/{cid_a}/evidence").json()["items"][0]
        assert item_a["sha256"] == expected_sha
        assert item_a["dhash"] is not None

        # 1) Global SHA-256 prefix search (>= 8 chars) finds matches across both cases
        hash_hits = client.get(
            "/api/search/hash", params={"sha256": expected_sha[:12]}
        )
        assert hash_hits.status_code == 200
        assert {h["case_id"] for h in hash_hits.json()} == {cid_a, cid_b}
        assert client.get("/api/search/hash", params={"sha256": "abc"}).status_code == 422

        # 2) Global perceptual dHash similarity search finds all 3 items across Case A & B
        sim_hits = client.get(
            "/api/search/similar",
            params={"dhash": item_a["dhash"], "max_distance": 6},
        )
        assert sim_hits.status_code == 200
        assert len(sim_hits.json()) == 3
        assert {h["case_id"] for h in sim_hits.json()} == {cid_a, cid_b}

        # 3) Per-item cross-case-matches excludes Case A and returns both Case B matches
        cross = client.get(f"/api/evidence/{item_a['id']}/cross-case-matches").json()
        assert cross["total_matches"] == 2
        assert all(m["case_id"] == cid_b for m in cross["matches"])
        match_types = {m["match_type"] for m in cross["matches"]}
        assert "exact_sha256" in match_types
        assert "similar_dhash" in match_types

        # 4) PATCH /api/cases/{id} updates metadata & writes audit log
        patch_resp = client.patch(
            f"/api/cases/{cid_b}",
            json={"name": "Case Beta (Renamed)", "investigator": "Sgt. Two"},
        )
        assert patch_resp.status_code == 200
        assert patch_resp.json()["name"] == "Case Beta (Renamed)"
        assert patch_resp.json()["investigator"] == "Sgt. Two"

        # 5) DELETE /api/cases/{id} returns 409 Conflict when case status == 'running'
        with app.state.db_manager.session_scope() as session:
            case_b_row = session.get(Case, cid_b)
            assert case_b_row is not None
            case_b_row.status = "running"
            session.commit()

        conflict_del = client.delete(f"/api/cases/{cid_b}")
        assert conflict_del.status_code == 409

        # Restore completed status and delete cleanly
        with app.state.db_manager.session_scope() as session:
            case_b_row = session.get(Case, cid_b)
            assert case_b_row is not None
            case_b_row.status = "completed"
            session.commit()

        ok_del = client.delete(f"/api/cases/{cid_b}")
        assert ok_del.status_code == 200
        assert ok_del.json() == {"deleted": True, "case_id": cid_b}

        # Confirm cascade deletion removed all Case B rows while Case A remains untouched
        assert client.get(f"/api/cases/{cid_b}").status_code == 404
        assert client.get(f"/api/cases/{cid_a}").status_code == 200
        with app.state.db_manager.session_scope() as session:
            assert session.scalar(select(func.count(EvidenceItem.id)).where(EvidenceItem.case_id == cid_b)) == 0
            assert session.scalar(select(func.count(Detection.id)).where(Detection.case_id == cid_b)) == 0
            assert session.scalar(select(func.count(AuditLog.id)).where(AuditLog.case_id == cid_b)) == 0
            assert session.scalar(select(func.count(EvidenceItem.id)).where(EvidenceItem.case_id == cid_a)) == 1


# ----------------------------------------------------------------------
# 4. Raw disk image (.dd) adapter: graceful fallback + real pytsk3 read-only test
# ----------------------------------------------------------------------


def test_disk_image_adapter_graceful_fallback_when_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When pytsk3 is unavailable, .dd files never crash scans and log disk_image_adapter_unavailable."""
    ev_dir = tmp_path / "disk_fallback_drive"
    ev_dir.mkdir()
    (ev_dir / "seized_usb.dd").write_bytes(b"\x00" * 4096)
    shutil.copy2(FIXTURES_DIR / "pistol_00125.jpg", ev_dir / "normal_photo.jpg")

    monkeypatch.setattr(disk_image_mod, "is_pytsk3_available", lambda: False)

    db_file = tmp_path / "cases" / "disk_fallback.db"
    settings = Settings(
        cases_dir=tmp_path / "cases",
        database_url=f"sqlite:///{db_file.as_posix()}",
        default_model_path=MODEL_PATH,
    )
    with TestClient(create_app(settings)) as client:
        case_id = client.post(
            "/api/cases",
            json={
                "name": "Disk Fallback Check",
                "investigator": "Det. Disk",
                "target_path": str(ev_dir),
            },
        ).json()["id"]

        assert client.post(f"/api/cases/{case_id}/scan/start").status_code == 200
        done = _wait_for_case_terminal(client, case_id)
        assert done["status"] == "completed"
        assert done["total_files_scanned"] == 1
        assert done["total_flagged"] == 1

        logs = client.get(f"/api/cases/{case_id}/audit-logs").json()
        unavail = [l for l in logs if l["event_type"] == "disk_image_adapter_unavailable"]
        assert len(unavail) == 1
        details = json.loads(unavail[0]["details_json"])
        assert details["reason"] == "pytsk3_not_installed"
        assert details["source_path"].endswith("seized_usb.dd")


def test_disk_image_adapter_readonly_pytsk3_parsing(tmp_path: Path) -> None:
    """When pytsk3 is installed, parse a real FAT12 .dd disk image read-only and detect embedded weapons."""
    if not disk_image_mod.is_pytsk3_available():
        pytest.skip("pytsk3 wheel not installed in this environment")

    ev_dir = tmp_path / "disk_live_drive"
    ev_dir.mkdir()
    pistol_bytes = (FIXTURES_DIR / "pistol_00125.jpg").read_bytes()
    dd_path = _create_minimal_fat12_dd(ev_dir / "usb_image.dd", b"PISTOL  JPG", pistol_bytes)
    pre_snapshot = _snapshot_directory(ev_dir)
    expected_dd_sha = sha256_file(dd_path)

    db_file = tmp_path / "cases" / "disk_live.db"
    settings = Settings(
        cases_dir=tmp_path / "cases",
        database_url=f"sqlite:///{db_file.as_posix()}",
        default_model_path=MODEL_PATH,
    )
    with TestClient(create_app(settings)) as client:
        case_id = client.post(
            "/api/cases",
            json={
                "name": "Live FAT12 Raw Disk Image Scan",
                "investigator": "Det. Sleuth",
                "target_path": str(ev_dir),
                "confidence_threshold": 0.35,
            },
        ).json()["id"]

        assert client.post(f"/api/cases/{case_id}/scan/start").status_code == 200
        done = _wait_for_case_terminal(client, case_id)
        assert done["status"] == "completed"
        assert done["total_files_scanned"] == 1
        assert done["total_flagged"] == 1

        items = client.get(f"/api/cases/{case_id}/evidence").json()["items"]
        disk_item = items[0]
        assert disk_item["media_type"] == "disk_image_file"
        assert disk_item["archive_member"] == "part0/PISTOL.JPG"
        assert disk_item["sha256"] == expected_dd_sha
        assert disk_item["extension_mismatch"] is False
        assert any(d["stage1_class"] == "handgun" for d in disk_item["detections"])

        # Preview renders directly from read-only FAT12 .dd image!
        prev = client.get(f"/api/evidence/{disk_item['id']}/preview")
        assert prev.status_code == 200
        assert prev.content[:3] == b"\xff\xd8\xff"

    # Strict read-only invariant preserved on .dd image
    assert _snapshot_directory(ev_dir) == pre_snapshot
