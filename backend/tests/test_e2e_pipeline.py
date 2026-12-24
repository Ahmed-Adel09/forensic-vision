"""End-to-end integration tests for the Forensic Vision Phase 1 backend.

Reads strictly from `backend/tests/fixtures/demo_images/` with zero external
repository dependencies.
"""

from __future__ import annotations

import csv
import io
import json
import shutil
import time
import zipfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw
from PIL.TiffImagePlugin import IFDRational
from sqlalchemy import func, select, text

from app.config import Settings
from app.db.models import AuditLog, Detection, EvidenceItem
from app.engine.classifier import NoOpStage2Classifier, OnnxStage2Classifier
from app.engine.detector import resolve_execution_providers
from app.engine.extractors import decode_image_with_metadata
from app.engine.hashing import sha256_file
from app.main import create_app

TESTS_DIR = Path(__file__).resolve().parent
BACKEND_DIR = TESTS_DIR.parent
REPO_ROOT = BACKEND_DIR.parent
FIXTURES_DIR = TESTS_DIR / "fixtures" / "demo_images"
MODEL_PATH = REPO_ROOT / "models" / "stage1" / "best.onnx"
STAGE2_MODEL_PATH = REPO_ROOT / "models" / "stage2" / "best.onnx"
STAGE2_LABELS_PATH = REPO_ROOT / "models" / "stage2" / "labels.json"


def _create_image_with_exif_and_gps(src_path: Path, dst_path: Path) -> None:
    """Copy a fixture JPEG and embed synthetic EXIF camera + GPS tags for metadata testing."""
    with Image.open(src_path) as img:
        rgb = img.convert("RGB")
        exif = img.getexif()
        exif[0x010F] = "ForensicCam"  # Image Make
        exif[0x0110] = "FC-9000"  # Image Model
        exif[0x0132] = "2026:12:20 14:30:00"  # DateTime
        exif[0x0131] = "ForensicVisionTestSuite"  # Software

        # Embed GPS IFD (37.7749 N, 122.4194 W)
        gps_ifd = exif.get_ifd(0x8825)
        gps_ifd[1] = "N"  # GPSLatitudeRef
        gps_ifd[2] = (IFDRational(37, 1), IFDRational(46, 1), IFDRational(2964, 100))  # GPSLatitude
        gps_ifd[3] = "W"  # GPSLongitudeRef
        gps_ifd[4] = (IFDRational(122, 1), IFDRational(25, 1), IFDRational(984, 100))  # GPSLongitude

        rgb.save(dst_path, format="JPEG", quality=95, exif=exif.tobytes())


def _letterbox_bgr(image_bgr: np.ndarray, width: int, height: int) -> np.ndarray:
    """Fit an image into a (width, height) canvas preserving aspect ratio."""
    h, w = image_bgr.shape[:2]
    scale = min(width / w, height / h)
    new_w, new_h = int(round(w * scale)), int(round(h * scale))
    resized = cv2.resize(image_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((height, width, 3), 20, dtype=np.uint8)
    y0 = (height - new_h) // 2
    x0 = (width - new_w) // 2
    canvas[y0 : y0 + new_h, x0 : x0 + new_w] = resized
    return canvas


def _create_3s_mp4_with_weapon(
    negative_start_img: Path,
    weapon_img: Path,
    negative_end_img: Path,
    out_video: Path,
    fps: float = 10.0,
    width: int = 640,
    height: int = 480,
) -> None:
    """Generate a 3-second MP4 video with an embedded weapon image during second 1..2."""
    frame_neg1 = _letterbox_bgr(cv2.imread(str(negative_start_img)), width, height)
    frame_weapon = _letterbox_bgr(cv2.imread(str(weapon_img)), width, height)
    frame_neg2 = _letterbox_bgr(cv2.imread(str(negative_end_img)), width, height)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_video), fourcc, fps, (width, height))
    assert writer.isOpened(), f"Failed to initialize OpenCV VideoWriter for {out_video}"
    try:
        frames_per_sec = int(round(fps))
        for _ in range(frames_per_sec):
            writer.write(frame_neg1)
        for _ in range(frames_per_sec):
            writer.write(frame_weapon)
        for _ in range(frames_per_sec):
            writer.write(frame_neg2)
    finally:
        writer.release()


def _snapshot_directory(root: Path) -> dict[str, tuple[str, int, int]]:
    """Record (sha256, size_bytes, mtime_ns) for every file under root."""
    snapshot: dict[str, tuple[str, int, int]] = {}
    for path in sorted(root.rglob("*")):
        if path.is_file():
            st = path.stat()
            snapshot[str(path.relative_to(root))] = (
                sha256_file(path),
                st.st_size,
                st.st_mtime_ns,
            )
    return snapshot


def _wait_for_case_terminal(
    client: TestClient, case_id: int, timeout_sec: float = 60.0
) -> dict[str, Any]:
    """Poll GET /api/cases/{id} until the background scan leaves 'running'."""
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        resp = client.get(f"/api/cases/{case_id}")
        assert resp.status_code == 200
        data = resp.json()
        if data["status"] in {"completed", "failed", "paused"}:
            return data
        time.sleep(0.05)
    raise TimeoutError(f"Case {case_id} did not reach terminal state within {timeout_sec}s")


@pytest.fixture()
def messy_evidence_dir(tmp_path: Path) -> dict[str, Any]:
    """Assemble a temporary messy evidence directory strictly from local demo_images fixtures."""
    assert FIXTURES_DIR.is_dir(), f"Missing fixtures directory: {FIXTURES_DIR}"
    assert MODEL_PATH.is_file(), f"Missing Stage 1 ONNX model: {MODEL_PATH}"

    evidence_root = tmp_path / "seized_drive"
    nested_dir = evidence_root / "Documents" / "2026_Q4"
    nested_dir.mkdir(parents=True, exist_ok=True)

    # 1. Standard pistol (with embedded EXIF + GPS), knife, and negative images
    pistol_std = evidence_root / "pistol_standard.jpg"
    _create_image_with_exif_and_gps(FIXTURES_DIR / "pistol_00125.jpg", pistol_std)

    knife_std = evidence_root / "knife_standard.jpg"
    shutil.copy2(FIXTURES_DIR / "knife_00339.jpg", knife_std)

    negative_std = evidence_root / "negative_scene.jpg"
    shutil.copy2(FIXTURES_DIR / "coco128_000000000081.jpg", negative_std)

    # Benign non-media text file (should be ignored by magic-byte walker)
    benign_txt = evidence_root / "readme.txt"
    benign_txt.write_text("Plain text investigator note — not media.\n", encoding="utf-8")

    # 2. Disguised evidence file: pistol JPEG renamed to quarterly_notes.txt
    disguised_txt = nested_dir / "quarterly_notes.txt"
    shutil.copy2(FIXTURES_DIR / "pistol_00486.jpg", disguised_txt)

    # 3. ZIP archive containing a knife image and a clean negative image
    archive_zip = evidence_root / "evidence_bundle.zip"
    with zipfile.ZipFile(archive_zip, mode="w", compression=zipfile.ZIP_STORED) as zf:
        zf.write(FIXTURES_DIR / "knife_01799.jpg", arcname="photos/knife_hidden.jpg")
        zf.write(FIXTURES_DIR / "coco128_000000000142.jpg", arcname="photos/benign_park.jpg")
        zf.writestr("notes.txt", "Non-media text inside zip archive")

    # 4. Short 3-second MP4 video containing an embedded weapon frame at t=1000ms
    video_mp4 = evidence_root / "surveillance_3s.mp4"
    _create_3s_mp4_with_weapon(
        negative_start_img=FIXTURES_DIR / "coco128_000000000544.jpg",
        weapon_img=FIXTURES_DIR / "pistol_00125.jpg",
        negative_end_img=FIXTURES_DIR / "coco128_000000000595.jpg",
        out_video=video_mp4,
    )

    return {
        "root": evidence_root,
        "pistol_std": pistol_std,
        "knife_std": knife_std,
        "negative_std": negative_std,
        "disguised_txt": disguised_txt,
        "archive_zip": archive_zip,
        "video_mp4": video_mp4,
    }


def test_e2e_forensic_pipeline(tmp_path: Path, messy_evidence_dir: dict[str, Any]) -> None:
    """Full end-to-end verification of ingestion, scanning, resume, review, preview, and reports."""
    evidence_root: Path = messy_evidence_dir["root"]
    pre_scan_snapshot = _snapshot_directory(evidence_root)

    db_file = tmp_path / "test_cases" / "forensic_e2e.db"
    settings = Settings(
        cases_dir=tmp_path / "test_cases",
        database_url=f"sqlite:///{db_file.as_posix()}",
        default_model_path=MODEL_PATH,
        default_provider="CPUExecutionProvider",
        default_confidence_threshold=0.35,
        default_video_sample_fps=1.0,
    )
    app = create_app(settings)

    with TestClient(app) as client:
        # ------------------------------------------------------------------
        # 1. Verify SQLite WAL mode & health endpoint
        # ------------------------------------------------------------------
        health = client.get("/api/health")
        assert health.status_code == 200
        health_data = health.json()
        assert health_data["status"] == "ok"
        assert health_data["version"] == "1.1.0"
        assert health_data["stage1_classes"] == ["handgun", "long_gun", "bladed_weapon"]
        assert health_data["stage2_active"] is True
        assert set(health_data["stage2_classes"]) == {
            "folding_tactical_knife",
            "graphic_icon",
            "kitchen_knife",
            "non_weapon_false_positive",
            "revolver",
            "rifle",
            "semi_auto_pistol",
            "shotgun",
        }

        with app.state.db_manager.session_scope() as session:
            journal_mode = session.execute(text("PRAGMA journal_mode")).scalar_one()
            assert str(journal_mode).lower() == "wal"

        # ------------------------------------------------------------------
        # 2. Create case and verify model SHA-256 chain of custody
        # ------------------------------------------------------------------
        expected_model_sha = sha256_file(MODEL_PATH)
        expected_stage2_sha = sha256_file(STAGE2_MODEL_PATH)
        create_resp = client.post(
            "/api/cases",
            json={
                "name": "Operation Nightwatch — Drive #01",
                "investigator": "Det. A. Vance",
                "target_path": str(evidence_root),
                "confidence_threshold": 0.35,
            },
        )
        assert create_resp.status_code == 201, create_resp.text
        case_data = create_resp.json()
        case_id = case_data["id"]
        assert case_data["status"] == "created"
        assert case_data["model_sha256"] == expected_model_sha
        assert case_data["stage2_active"] is True
        assert case_data["stage2_model_sha256"] == expected_stage2_sha
        assert case_data["provider"] == "CPUExecutionProvider"

        list_resp = client.get("/api/cases")
        assert list_resp.status_code == 200
        assert any(c["id"] == case_id for c in list_resp.json())

        # ------------------------------------------------------------------
        # 3. Start scan & verify WebSocket progress + completion
        # ------------------------------------------------------------------
        start_resp = client.post(f"/api/cases/{case_id}/scan/start")
        assert start_resp.status_code == 200, start_resp.text
        assert start_resp.json()["status"] == "running"

        ws_messages: list[dict[str, Any]] = []
        with client.websocket_connect(f"/ws/cases/{case_id}/progress") as ws:
            deadline = time.monotonic() + 60.0
            while time.monotonic() < deadline:
                msg = ws.receive_json()
                ws_messages.append(msg)
                assert msg["case_id"] == case_id
                assert "total_files_scanned" in msg
                assert "throughput_fps" in msg
                if msg["status"] in {"completed", "failed"}:
                    break

        assert ws_messages, "Expected at least one WebSocket progress message"
        assert ws_messages[-1]["status"] == "completed"

        completed_case = _wait_for_case_terminal(client, case_id)
        assert completed_case["status"] == "completed"
        assert completed_case["completed_at"] is not None
        # Expected scanned items:
        # 3 standard images + 1 disguised .txt image + 2 zip image members + 3 video frames (1 FPS on 3s) = 9
        assert completed_case["total_files_scanned"] == 9
        assert completed_case["total_flagged"] >= 5

        # ------------------------------------------------------------------
        # 4. Verify strict read-only invariant (ZERO mutations to source files)
        # ------------------------------------------------------------------
        post_scan_snapshot = _snapshot_directory(evidence_root)
        assert post_scan_snapshot == pre_scan_snapshot, (
            "Read-only forensic invariant violated: target evidence files changed!"
        )

        # ------------------------------------------------------------------
        # 5. Verify disguised .txt file caught with extension_mismatch=True & pistol detection
        # ------------------------------------------------------------------
        mismatch_resp = client.get(
            f"/api/cases/{case_id}/evidence",
            params={"extension_mismatch": True, "stage1_class": "handgun"},
        )
        assert mismatch_resp.status_code == 200
        mismatch_payload = mismatch_resp.json()
        assert mismatch_payload["total"] == 1
        disguised_item = mismatch_payload["items"][0]
        assert Path(disguised_item["source_path"]).name == "quarterly_notes.txt"
        assert disguised_item["extension_mismatch"] is True
        assert disguised_item["file_extension"] == ".txt"
        assert disguised_item["detected_mime"] == "image/jpeg"
        assert disguised_item["sha256"] == sha256_file(messy_evidence_dir["disguised_txt"])
        assert any(d["stage1_class"] == "handgun" for d in disguised_item["detections"])

        # ------------------------------------------------------------------
        # 6. Verify in-memory ZIP knife image, video frame timestamps, and EXIF/GPS
        # ------------------------------------------------------------------
        all_ev_resp = client.get(
            f"/api/cases/{case_id}/evidence", params={"page": 1, "page_size": 100}
        )
        assert all_ev_resp.status_code == 200
        all_ev = all_ev_resp.json()
        assert all_ev["total"] == 9
        items = all_ev["items"]

        # Standard pistol item with EXIF + GPS
        std_pistol_items = [
            it for it in items if Path(it["source_path"]).name == "pistol_standard.jpg"
        ]
        assert len(std_pistol_items) == 1
        std_pistol = std_pistol_items[0]
        assert any(d["stage1_class"] == "handgun" for d in std_pistol["detections"])
        assert std_pistol["exif_json"] is not None
        parsed_exif = json.loads(std_pistol["exif_json"])
        assert parsed_exif.get("camera_make") == "ForensicCam"
        assert parsed_exif.get("camera_model") == "FC-9000"
        assert "gps" in parsed_exif
        assert abs(parsed_exif["gps"]["latitude"] - 37.7749) < 0.01
        assert abs(parsed_exif["gps"]["longitude"] - (-122.4194)) < 0.01

        # In-memory ZIP archive items
        expected_zip_sha = sha256_file(messy_evidence_dir["archive_zip"])
        archive_items = [it for it in items if it["media_type"] == "archive_image"]
        assert len(archive_items) == 2
        assert all(it["sha256"] == expected_zip_sha for it in archive_items)
        zip_knife_items = [
            it for it in archive_items if it["archive_member"] == "photos/knife_hidden.jpg"
        ]
        assert len(zip_knife_items) == 1
        zip_knife = zip_knife_items[0]
        assert any(d["stage1_class"] == "bladed_weapon" for d in zip_knife["detections"])

        zip_benign_items = [
            it for it in archive_items if it["archive_member"] == "photos/benign_park.jpg"
        ]
        assert len(zip_benign_items) == 1
        assert zip_benign_items[0]["detections"] == []

        # Video frames with deterministic frame_timestamp_ms & weapon detection
        expected_video_sha = sha256_file(messy_evidence_dir["video_mp4"])
        video_items = [it for it in items if it["media_type"] == "video_frame"]
        assert len(video_items) == 3
        assert all(it["sha256"] == expected_video_sha for it in video_items)
        assert sorted(it["frame_timestamp_ms"] for it in video_items) == [0, 1000, 2000]

        flagged_video_frames = [
            it
            for it in video_items
            if any(d["stage1_class"] == "handgun" for d in it["detections"])
        ]
        assert len(flagged_video_frames) >= 1
        assert any(it["frame_timestamp_ms"] == 1000 for it in flagged_video_frames)

        # Verify live Stage 2 v2 6-class fine-grained output and chain-of-custody fields
        assert completed_case["stage2_active"] is True
        assert completed_case["stage2_model_sha256"] == expected_stage2_sha
        pistol_subtypes = {"revolver", "semi_auto_pistol"}
        knife_subtypes = {"kitchen_knife", "folding_tactical_knife"}
        reject_classes = {"non_weapon_false_positive", "graphic_icon"}
        all_detections = [d for it in items for d in it["detections"]]
        assert all_detections
        # OnnxStage2Classifier returns None (subtype=None, conf=None) when top_conf < 0.85 (abstention);
        # non-abstained detections must carry a valid non-empty subtype and confidence >= 0.85.
        assert all(
            (d["stage2_subtype"] is None and d["stage2_conf"] is None)
            or (
                isinstance(d["stage2_subtype"], str)
                and bool(d["stage2_subtype"].strip())
                and isinstance(d["stage2_conf"], float)
                and 0.85 <= d["stage2_conf"] <= 1.0
            )
            for d in all_detections
        )
        assert all(d["stage2_subtype"] not in reject_classes for d in all_detections)
        assert any(d["stage2_subtype"] in pistol_subtypes for d in std_pistol["detections"])
        assert any(d["stage2_subtype"] in knife_subtypes for d in zip_knife["detections"])
        std_knife_items = [
            it for it in items if Path(it["source_path"]).name == "knife_standard.jpg"
        ]
        assert len(std_knife_items) == 1
        assert any(
            d["stage2_subtype"] in knife_subtypes for d in std_knife_items[0]["detections"]
        )
        disguised_items = [
            it for it in items if Path(it["source_path"]).name == "quarterly_notes.txt"
        ]
        assert len(disguised_items) == 1
        assert any(
            d["stage2_subtype"] in pistol_subtypes for d in disguised_items[0]["detections"]
        )
        assert any(
            d["stage2_subtype"] in pistol_subtypes
            for it in flagged_video_frames
            for d in it["detections"]
        )

        # ------------------------------------------------------------------
        # 7. Verify resuming completed scan skips processed items with ZERO duplicates
        # ------------------------------------------------------------------
        with app.state.db_manager.session_scope() as session:
            ev_count_before = int(
                session.scalar(
                    select(func.count(EvidenceItem.id)).where(EvidenceItem.case_id == case_id)
                )
                or 0
            )
            det_count_before = int(
                session.scalar(
                    select(func.count(Detection.id)).where(Detection.case_id == case_id)
                )
                or 0
            )

        resume_resp = client.post(f"/api/cases/{case_id}/scan/resume")
        assert resume_resp.status_code == 200, resume_resp.text
        resumed_case = _wait_for_case_terminal(client, case_id)
        assert resumed_case["status"] == "completed"
        assert resumed_case["total_files_scanned"] == completed_case["total_files_scanned"]
        assert resumed_case["total_flagged"] == completed_case["total_flagged"]

        with app.state.db_manager.session_scope() as session:
            ev_count_after = int(
                session.scalar(
                    select(func.count(EvidenceItem.id)).where(EvidenceItem.case_id == case_id)
                )
                or 0
            )
            det_count_after = int(
                session.scalar(
                    select(func.count(Detection.id)).where(Detection.case_id == case_id)
                )
                or 0
            )
            resume_completed_logs = list(
                session.scalars(
                    select(AuditLog)
                    .where(AuditLog.case_id == case_id, AuditLog.event_type == "scan_completed")
                    .order_by(AuditLog.id.asc())
                ).all()
            )

        assert ev_count_after == ev_count_before == 9
        assert det_count_after == det_count_before
        assert len(resume_completed_logs) == 2
        second_completion = json.loads(resume_completed_logs[-1].details_json)
        assert second_completion["is_resume"] is True
        assert second_completion["newly_processed"] == 0
        assert second_completion["skipped_existing"] == 9

        # ------------------------------------------------------------------
        # 8. Verify analyst verdict review + audit log persistence + filter
        # ------------------------------------------------------------------
        target_det_id = disguised_item["detections"][0]["id"]
        review_resp = client.patch(
            f"/api/detections/{target_det_id}/review",
            json={
                "review_status": "confirmed",
                "analyst_notes": "Confirmed disguised handgun image inside quarterly_notes.txt",
            },
        )
        assert review_resp.status_code == 200, review_resp.text
        reviewed_det = review_resp.json()
        assert reviewed_det["review_status"] == "confirmed"
        assert reviewed_det["analyst_notes"] == (
            "Confirmed disguised handgun image inside quarterly_notes.txt"
        )
        assert reviewed_det["reviewed_at"] is not None

        # Verify audit_logs entry written for detection review
        with app.state.db_manager.session_scope() as session:
            review_logs = list(
                session.scalars(
                    select(AuditLog).where(
                        AuditLog.case_id == case_id,
                        AuditLog.event_type == "detection_reviewed",
                    )
                ).all()
            )
        assert len(review_logs) == 1
        review_log_details = json.loads(review_logs[0].details_json)
        assert review_log_details["detection_id"] == target_det_id
        assert review_log_details["previous_status"] == "pending"
        assert review_log_details["new_status"] == "confirmed"

        # Filter evidence by review_status=confirmed & min_conf
        confirmed_resp = client.get(
            f"/api/cases/{case_id}/evidence",
            params={"review_status": "confirmed", "min_conf": 0.50},
        )
        assert confirmed_resp.status_code == 200
        assert confirmed_resp.json()["total"] == 1
        assert confirmed_resp.json()["items"][0]["id"] == disguised_item["id"]

        # ------------------------------------------------------------------
        # 9. Verify on-the-fly annotated JPEG previews across ALL 3 media types
        # ------------------------------------------------------------------
        for preview_target in (disguised_item, zip_knife, flagged_video_frames[0]):
            preview_resp = client.get(f"/api/evidence/{preview_target['id']}/preview")
            assert preview_resp.status_code == 200, (
                f"Preview failed for item {preview_target['id']} ({preview_target['media_type']})"
            )
            assert preview_resp.headers["content-type"].startswith("image/jpeg")
            jpeg_bytes = preview_resp.content
            assert jpeg_bytes[:3] == b"\xff\xd8\xff", "Response must be valid JPEG bytes"
            with Image.open(io.BytesIO(jpeg_bytes)) as pil_preview:
                assert pil_preview.format == "JPEG"
                assert pil_preview.width > 0 and pil_preview.height > 0

        # ------------------------------------------------------------------
        # 10. Verify CSV, JSON, and self-contained HTML reports
        # ------------------------------------------------------------------
        csv_resp = client.get(f"/api/cases/{case_id}/report", params={"format": "csv"})
        assert csv_resp.status_code == 200
        assert "text/csv" in csv_resp.headers["content-type"]
        csv_rows = list(csv.DictReader(io.StringIO(csv_resp.text)))
        assert len(csv_rows) >= 9
        assert all(row["model_sha256"] == expected_model_sha for row in csv_rows)
        assert any(
            row["extension_mismatch"] == "True" and row["review_status"] == "confirmed"
            for row in csv_rows
        )

        json_resp = client.get(f"/api/cases/{case_id}/report", params={"format": "json"})
        assert json_resp.status_code == 200
        json_report = json_resp.json()
        assert json_report["case"]["model_sha256"] == expected_model_sha
        assert json_report["summary"]["evidence_items_total"] == 9
        assert json_report["summary"]["extension_mismatches_total"] == 1
        assert json_report["summary"]["review_counts"]["confirmed"] == 1

        html_resp = client.get(f"/api/cases/{case_id}/report", params={"format": "html"})
        assert html_resp.status_code == 200
        assert "text/html" in html_resp.headers["content-type"]
        html_body = html_resp.text
        assert "<!DOCTYPE html>" in html_body
        assert expected_model_sha in html_body
        assert disguised_item["sha256"] in html_body
        assert "data:image/jpeg;base64," in html_body
        assert "EXTENSION MISMATCH" in html_body
        assert "ForensicCam" in html_body
        assert "GPS Coordinates" in html_body
        assert "Confirmed disguised handgun image" in html_body
        # Strictly self-contained HTML (no external CDN stylesheets or scripts)
        assert "http://" not in html_body and "https://" not in html_body

        # Re-verify zero mutations even after previews and HTML thumbnail rendering
        assert _snapshot_directory(evidence_root) == pre_scan_snapshot


def test_pause_and_resume_checkpointing(tmp_path: Path) -> None:
    """Verify pausing an active scan checkpoints to SQLite and resuming completes with zero duplicates."""
    evidence_root = tmp_path / "pause_resume_drive"
    for batch_name in ("batch_a", "batch_b"):
        batch_dir = evidence_root / batch_name
        batch_dir.mkdir(parents=True, exist_ok=True)
        for fixture_img in sorted(FIXTURES_DIR.glob("*.jpg")):
            shutil.copy2(fixture_img, batch_dir / fixture_img.name)

    fixture_count = len(list(FIXTURES_DIR.glob("*.jpg")))
    assert fixture_count >= 19
    expected_total = len(list(evidence_root.rglob("*.jpg")))
    assert expected_total == 2 * fixture_count

    db_file = tmp_path / "pause_cases" / "pause_resume.db"
    settings = Settings(
        cases_dir=tmp_path / "pause_cases",
        database_url=f"sqlite:///{db_file.as_posix()}",
        default_model_path=MODEL_PATH,
        default_provider="CPUExecutionProvider",
        default_confidence_threshold=0.35,
    )
    app = create_app(settings)

    with TestClient(app) as client:
        create_resp = client.post(
            "/api/cases",
            json={
                "name": "Pause/Resume Checkpoint Verification",
                "investigator": "Analyst R. Cole",
                "target_path": str(evidence_root),
                "confidence_threshold": 0.35,
            },
        )
        assert create_resp.status_code == 201
        case_id = create_resp.json()["id"]

        # Pausing before start should return 409 Conflict
        assert client.post(f"/api/cases/{case_id}/scan/pause").status_code == 409

        start_resp = client.post(f"/api/cases/{case_id}/scan/start")
        assert start_resp.status_code == 200

        # Wait briefly until at least 1 item is checkpointed, then pause mid-scan
        deadline = time.monotonic() + 15.0
        while time.monotonic() < deadline:
            cur = client.get(f"/api/cases/{case_id}").json()
            if cur["total_files_scanned"] >= 1 or cur["status"] != "running":
                break
            time.sleep(0.02)

        pause_resp = client.post(f"/api/cases/{case_id}/scan/pause")
        if pause_resp.status_code == 200:
            paused_case = pause_resp.json()
            assert paused_case["status"] in {"paused", "completed"}
            if paused_case["status"] == "paused":
                assert 1 <= paused_case["total_files_scanned"] < expected_total

        # Resume and wait for completion
        resume_resp = client.post(f"/api/cases/{case_id}/scan/resume")
        assert resume_resp.status_code == 200
        final_case = _wait_for_case_terminal(client, case_id)
        assert final_case["status"] == "completed"
        assert final_case["total_files_scanned"] == expected_total

        with app.state.db_manager.session_scope() as session:
            db_count = int(
                session.scalar(
                    select(func.count(EvidenceItem.id)).where(EvidenceItem.case_id == case_id)
                )
                or 0
            )
            distinct_paths = int(
                session.scalar(
                    select(func.count(func.distinct(EvidenceItem.source_path))).where(
                        EvidenceItem.case_id == case_id
                    )
                )
                or 0
            )
        assert db_count == expected_total
        assert distinct_paths == expected_total


def test_v11_three_family_eight_class_e2e_and_rejections(tmp_path: Path) -> None:
    """Verify full v1.1 two-stage pipeline across handgun, long_gun (rifle+shotgun), bladed_weapon, negatives, and graphic_icon rejection."""
    fixture_files = sorted(FIXTURES_DIR.glob("*.jpg"))
    assert len(fixture_files) >= 19, "Expected 5 handguns + 4 long guns + 5 blades + 5 negatives"

    db_file = tmp_path / "v11_cases" / "v11_e2e.db"
    settings = Settings(
        cases_dir=tmp_path / "v11_cases",
        database_url=f"sqlite:///{db_file.as_posix()}",
        default_model_path=MODEL_PATH,
        stage2_enabled=True,
        stage2_model_path=STAGE2_MODEL_PATH,
        stage2_labels_path=STAGE2_LABELS_PATH,
        default_provider="CPUExecutionProvider",
        default_confidence_threshold=0.35,
    )
    app = create_app(settings)

    with TestClient(app) as client:
        create_resp = client.post(
            "/api/cases",
            json={
                "name": "v1.1 3-Family / 8-Class Full Fixture Verification",
                "investigator": "Det. Forensics",
                "target_path": str(FIXTURES_DIR),
                "confidence_threshold": 0.35,
            },
        )
        assert create_resp.status_code == 201, create_resp.text
        case_id = create_resp.json()["id"]

        assert client.post(f"/api/cases/{case_id}/scan/start").status_code == 200
        completed = _wait_for_case_terminal(client, case_id)
        assert completed["status"] == "completed"
        assert completed["total_files_scanned"] == len(fixture_files)

        all_ev = client.get(
            f"/api/cases/{case_id}/evidence", params={"page": 1, "page_size": 100}
        ).json()
        assert all_ev["total"] == len(fixture_files)
        assert set(all_ev["available_stage1_classes"]) == {
            "handgun",
            "long_gun",
            "bladed_weapon",
        }

        by_name = {Path(it["source_path"]).name: it for it in all_ev["items"]}
        reject_classes = {"non_weapon_false_positive", "graphic_icon"}

        # 1) All 5 COCO negatives must produce zero detections
        coco_names = [n for n in by_name if n.startswith("coco128_")]
        assert len(coco_names) == 5
        for name in coco_names:
            assert by_name[name]["detections"] == [], f"Unexpected FP on negative {name}"

        # 2) All 3 weapon families detected cleanly with zero weapon false rejections
        observed_subtypes_by_family: dict[str, set[str]] = {
            "handgun": set(),
            "long_gun": set(),
            "bladed_weapon": set(),
        }

        for name, item in by_name.items():
            if name.startswith("coco128_"):
                continue
            dets = item["detections"]
            assert dets, f"Missed weapon detection on {name}"
            if name.startswith("pistol_"):
                expected_family = "handgun"
            elif name.startswith("long_gun_"):
                expected_family = "long_gun"
            elif name.startswith("knife_"):
                expected_family = "bladed_weapon"
            else:
                pytest.fail(f"Unexpected fixture filename prefix: {name}")

            assert any(d["stage1_class"] == expected_family for d in dets), (
                f"Expected Stage 1 '{expected_family}' on {name}, got {dets}"
            )
            for d in dets:
                assert d["stage2_subtype"] not in reject_classes, (
                    f"Unexpected Stage 2 false rejection on {name}: {d}"
                )
                if d["stage2_subtype"] is not None:
                    assert d["stage2_conf"] is not None and d["stage2_conf"] >= 0.85
                    if d["stage1_class"] in observed_subtypes_by_family:
                        observed_subtypes_by_family[d["stage1_class"]].add(d["stage2_subtype"])

        # All 6 weapon sub-types must appear across the unseen fixture set
        assert {"revolver", "semi_auto_pistol"}.issubset(observed_subtypes_by_family["handgun"])
        assert {"rifle", "shotgun"}.issubset(observed_subtypes_by_family["long_gun"])
        assert {"kitchen_knife", "folding_tactical_knife"}.issubset(
            observed_subtypes_by_family["bladed_weapon"]
        )

        # 3) Verify API filtering for long_gun, rifle, and shotgun + preview rendering
        lg_resp = client.get(
            f"/api/cases/{case_id}/evidence", params={"stage1_class": "long_gun"}
        ).json()
        assert lg_resp["total"] >= 4

        rifle_resp = client.get(
            f"/api/cases/{case_id}/evidence",
            params={"stage1_class": "long_gun", "stage2_subtype": "rifle"},
        ).json()
        assert rifle_resp["total"] >= 2

        shotgun_resp = client.get(
            f"/api/cases/{case_id}/evidence",
            params={"stage1_class": "long_gun", "stage2_subtype": "shotgun"},
        ).json()
        assert shotgun_resp["total"] >= 2

        preview = client.get(f"/api/evidence/{shotgun_resp['items'][0]['id']}/preview")
        assert preview.status_code == 200
        assert preview.content[:3] == b"\xff\xd8\xff"

    # 4) Verify Stage 2 v3 rejects flat vector-style transparent PNG icon as graphic_icon
    icon_img = Image.new("RGBA", (224, 224), (0, 0, 0, 0))
    draw = ImageDraw.Draw(icon_img)
    draw.rounded_rectangle([32, 32, 192, 192], radius=24, outline=(30, 30, 30, 255), width=12)
    draw.ellipse([72, 72, 152, 152], outline=(30, 30, 30, 255), width=12)
    draw.line([138, 138, 174, 174], fill=(30, 30, 30, 255), width=12)
    buf = io.BytesIO()
    icon_img.save(buf, format="PNG")
    decoded_icon = decode_image_with_metadata(buf.getvalue())

    stage2_clf = OnnxStage2Classifier(
        model_path=STAGE2_MODEL_PATH,
        labels_path=STAGE2_LABELS_PATH,
    )
    icon_res = stage2_clf.classify(decoded_icon.image_rgb, (10.0, 10.0, 214.0, 214.0), "handgun")
    assert icon_res is not None
    assert icon_res.subtype == "graphic_icon"
    assert icon_res.confidence >= 0.85
    assert icon_res.is_rejected is True


def test_promoted_model_manifests_sha256_parity() -> None:
    """Verify promoted Stage 1 v3 and Stage 2 v3 manifests and labels.json match active ONNX weights on disk."""
    s1_dir = REPO_ROOT / "models" / "stage1"
    s1_manifest = json.loads((s1_dir / "model_manifest.json").read_text(encoding="utf-8"))
    assert s1_manifest["stage"] == "stage1_v3"
    assert s1_manifest["classes"] == {"0": "handgun", "1": "long_gun", "2": "bladed_weapon"}
    for rel_path, meta in s1_manifest["artifacts"].items():
        artifact = s1_dir / rel_path
        assert artifact.is_file(), f"Missing Stage 1 manifest artifact: {rel_path}"
        assert sha256_file(artifact) == meta["sha256"]

    s2_dir = REPO_ROOT / "models" / "stage2"
    s2_manifest = json.loads((s2_dir / "model_manifest.json").read_text(encoding="utf-8"))
    s2_labels = json.loads((s2_dir / "labels.json").read_text(encoding="utf-8"))
    assert s2_manifest["stage"] == "stage2_v3"
    assert len(s2_labels["classes"]) == 8
    assert s2_labels["confidence_threshold"] == 0.85
    assert s2_labels["model_sha256"] == sha256_file(STAGE2_MODEL_PATH)
    for rel_path, meta in s2_manifest["artifacts"].items():
        artifact = s2_dir / rel_path
        assert artifact.is_file(), f"Missing Stage 2 manifest artifact: {rel_path}"
        assert sha256_file(artifact) == meta["sha256"]


def test_provider_fallback_and_stage2_stub() -> None:
    """Verify unavailable ORT provider falls back to CPU and Stage 2 stub returns None."""
    providers = resolve_execution_providers("NonExistentHardwareProvider")
    assert providers == ["CPUExecutionProvider"]

    stub = NoOpStage2Classifier()
    dummy_img = np.zeros((64, 64, 3), dtype=np.uint8)
    assert stub.classify(dummy_img, (5.0, 5.0, 30.0, 30.0), "handgun") is None
