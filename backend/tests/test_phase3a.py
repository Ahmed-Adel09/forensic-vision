"""Phase 3A tests: native folder picker API, producer-consumer parity, and EP fallback telemetry."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import time
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.api import system as system_api
from app.config import Settings
from app.engine.detector import Stage1Detector
from app.main import create_app
from tests.test_e2e_pipeline import (
    FIXTURES_DIR,
    MODEL_PATH,
    REPO_ROOT,
    _snapshot_directory,
    _wait_for_case_terminal,
    messy_evidence_dir,  # noqa: F401 - pytest fixture import
)


def _canonical_case_evidence(items: list[dict[str, Any]]) -> list[tuple[Any, ...]]:
    """Convert case evidence items + detections into a deterministic comparable signature."""
    canonical: list[tuple[Any, ...]] = []
    for item in items:
        exif_obj = json.loads(item["exif_json"]) if item["exif_json"] else None
        dets = tuple(
            sorted(
                (
                    d["stage1_class"],
                    round(float(d["stage1_conf"]), 5),
                    round(float(d["bbox_x1"]), 2),
                    round(float(d["bbox_y1"]), 2),
                    round(float(d["bbox_x2"]), 2),
                    round(float(d["bbox_y2"]), 2),
                )
                for d in item["detections"]
            )
        )
        canonical.append(
            (
                item["source_path"],
                item["archive_member"],
                item["media_type"],
                item["detected_mime"],
                item["file_extension"],
                item["extension_mismatch"],
                item["sha256"],
                item["file_size_bytes"],
                item["frame_timestamp_ms"],
                json.dumps(exif_obj, sort_keys=True) if exif_obj is not None else None,
                dets,
            )
        )
    canonical.sort(key=lambda row: (row[0], row[1] or "", row[8] if row[8] is not None else -1))
    return canonical


# ----------------------------------------------------------------------
# 1. POST /api/system/pick-folder (headless subprocess-mocked tests)
# ----------------------------------------------------------------------


def test_pick_folder_returns_selected_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """POST /api/system/pick-folder returns {'path': <selected>} when user picks a folder."""
    expected_path = str(tmp_path / "seized_usb")

    def fake_run(cmd: list[str], timeout_sec: float = 180.0) -> subprocess.CompletedProcess[str]:
        assert isinstance(cmd, list) and len(cmd) >= 2
        return subprocess.CompletedProcess(
            args=cmd, returncode=0, stdout=f"{expected_path}\r\n", stderr=""
        )

    monkeypatch.setattr(system_api, "_run_picker_subprocess", fake_run)

    settings = Settings(
        cases_dir=tmp_path / "cases",
        database_url=f"sqlite:///{(tmp_path / 'cases' / 'pick.db').as_posix()}",
    )
    with TestClient(create_app(settings)) as client:
        resp = client.post("/api/system/pick-folder")
        assert resp.status_code == 200
        assert resp.json() == {"path": expected_path}


def test_pick_folder_cancellation_and_headless_safety(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cancellation, non-zero GUI exit, timeout, and OSError all return {'path': None} cleanly."""
    settings = Settings(
        cases_dir=tmp_path / "cases",
        database_url=f"sqlite:///{(tmp_path / 'cases' / 'pick_cancel.db').as_posix()}",
    )
    app = create_app(settings)

    with TestClient(app) as client:
        # Case A: User clicked Cancel -> empty stdout
        monkeypatch.setattr(
            system_api,
            "_run_picker_subprocess",
            lambda cmd, timeout_sec=180.0: subprocess.CompletedProcess(
                args=cmd, returncode=0, stdout="", stderr=""
            ),
        )
        r_cancel = client.post("/api/system/pick-folder")
        assert r_cancel.status_code == 200
        assert r_cancel.json() == {"path": None}

        # Case B: Headless GUI failure -> non-zero exit code
        monkeypatch.setattr(
            system_api,
            "_run_picker_subprocess",
            lambda cmd, timeout_sec=180.0: subprocess.CompletedProcess(
                args=cmd, returncode=1, stdout="", stderr="no display name"
            ),
        )
        r_headless = client.post("/api/system/pick-folder")
        assert r_headless.status_code == 200
        assert r_headless.json() == {"path": None}

        # Case C: Subprocess timeout
        def raise_timeout(cmd: list[str], timeout_sec: float = 180.0) -> Any:
            raise subprocess.TimeoutExpired(cmd=cmd, timeout=timeout_sec)

        monkeypatch.setattr(system_api, "_run_picker_subprocess", raise_timeout)
        r_timeout = client.post("/api/system/pick-folder")
        assert r_timeout.status_code == 200
        assert r_timeout.json() == {"path": None}

        # Case D: Missing executable / OSError
        def raise_oserror(cmd: list[str], timeout_sec: float = 180.0) -> Any:
            raise FileNotFoundError("powershell not found")

        monkeypatch.setattr(system_api, "_run_picker_subprocess", raise_oserror)
        r_oserr = client.post("/api/system/pick-folder")
        assert r_oserr.status_code == 200
        assert r_oserr.json() == {"path": None}


# ----------------------------------------------------------------------
# 2. Multi-worker producer-consumer parity vs sequential baseline
# ----------------------------------------------------------------------


def _run_scan_and_collect(
    tmp_path: Path,
    label: str,
    evidence_root: Path,
    scan_workers: int,
    scan_queue_size: int,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    db_file = tmp_path / f"{label}_cases" / f"{label}.db"
    settings = Settings(
        cases_dir=tmp_path / f"{label}_cases",
        database_url=f"sqlite:///{db_file.as_posix()}",
        default_model_path=MODEL_PATH,
        default_provider="CPUExecutionProvider",
        default_confidence_threshold=0.35,
        default_video_sample_fps=1.0,
        scan_workers=scan_workers,
        scan_queue_size=scan_queue_size,
    )
    app = create_app(settings)
    with TestClient(app) as client:
        create_resp = client.post(
            "/api/cases",
            json={
                "name": f"Parity Run ({label})",
                "investigator": "Forensic Parity Verifier",
                "target_path": str(evidence_root),
                "confidence_threshold": 0.35,
            },
        )
        assert create_resp.status_code == 201
        case_id = create_resp.json()["id"]

        start_resp = client.post(f"/api/cases/{case_id}/scan/start")
        assert start_resp.status_code == 200
        completed = _wait_for_case_terminal(client, case_id)
        assert completed["status"] == "completed"

        ev_resp = client.get(
            f"/api/cases/{case_id}/evidence", params={"page": 1, "page_size": 100}
        )
        assert ev_resp.status_code == 200
        items = ev_resp.json()["items"]

        # Verify idempotent resume skips all already-processed artifacts with zero duplicates
        resume_resp = client.post(f"/api/cases/{case_id}/scan/resume")
        assert resume_resp.status_code == 200
        resumed = _wait_for_case_terminal(client, case_id)
        assert resumed["status"] == "completed"
        assert resumed["total_files_scanned"] == completed["total_files_scanned"]
        assert resumed["total_flagged"] == completed["total_flagged"]

        ev_after_resume = client.get(
            f"/api/cases/{case_id}/evidence", params={"page": 1, "page_size": 100}
        ).json()
        assert ev_after_resume["total"] == len(items)

        logs = client.get(f"/api/cases/{case_id}/audit-logs").json()
        completion_logs = [l for l in logs if l["event_type"] == "scan_completed"]
        assert len(completion_logs) == 2
        second_completion = json.loads(completion_logs[-1]["details_json"])
        return completed, items, second_completion


def test_producer_consumer_parity_with_sequential_baseline(
    tmp_path: Path, messy_evidence_dir: dict[str, Any]  # noqa: F811
) -> None:
    """Bounded multi-worker pipeline (workers=4) matches sequential (workers=1) byte-for-byte."""
    evidence_root: Path = messy_evidence_dir["root"]
    pre_snapshot = _snapshot_directory(evidence_root)

    seq_case, seq_items, seq_resume_details = _run_scan_and_collect(
        tmp_path=tmp_path,
        label="seq_w1",
        evidence_root=evidence_root,
        scan_workers=1,
        scan_queue_size=4,
    )
    par_case, par_items, par_resume_details = _run_scan_and_collect(
        tmp_path=tmp_path,
        label="par_w4",
        evidence_root=evidence_root,
        scan_workers=4,
        scan_queue_size=4,
    )

    assert seq_case["total_files_scanned"] == par_case["total_files_scanned"] == 9
    assert seq_case["total_flagged"] == par_case["total_flagged"]
    assert _canonical_case_evidence(par_items) == _canonical_case_evidence(seq_items)

    # Confirm resume skipped every checkpointed item with zero re-processing
    assert seq_resume_details["newly_processed"] == 0
    assert seq_resume_details["skipped_existing"] == 9
    assert par_resume_details["newly_processed"] == 0
    assert par_resume_details["skipped_existing"] == 9
    assert par_resume_details["scan_workers"] == 4

    # Strict read-only invariant preserved across both runs
    assert _snapshot_directory(evidence_root) == pre_snapshot


# ----------------------------------------------------------------------
# 3. Graceful fallback & active provider telemetry for unavailable EP
# ----------------------------------------------------------------------


def test_unavailable_provider_fallback_and_telemetry(tmp_path: Path) -> None:
    """Unavailable EP falls back cleanly to CPUExecutionProvider and surfaces in case + WS + audit log."""
    # Direct detector check
    detector = Stage1Detector(model_path=MODEL_PATH, provider="NonExistentHardwareEP")
    assert detector.requested_provider == "NonExistentHardwareEP"
    assert detector.active_provider == "CPUExecutionProvider"
    assert detector.fallback_occurred is True

    # Full pipeline check: create case requesting unavailable provider and observe WS + DB + AuditLog
    db_file = tmp_path / "fallback_cases" / "fallback.db"
    settings = Settings(
        cases_dir=tmp_path / "fallback_cases",
        database_url=f"sqlite:///{db_file.as_posix()}",
        default_model_path=MODEL_PATH,
        scan_workers=2,
        scan_queue_size=4,
    )
    app = create_app(settings)

    with TestClient(app) as client:
        create_resp = client.post(
            "/api/cases",
            json={
                "name": "Provider Fallback Telemetry Test",
                "investigator": "Det. Fallback",
                "target_path": "backend/tests/fixtures/demo_images",
                "provider": "NonExistentHardwareEP",
                "confidence_threshold": 0.35,
            },
        )
        assert create_resp.status_code == 201
        case_id = create_resp.json()["id"]
        assert create_resp.json()["provider"] == "NonExistentHardwareEP"

        start_resp = client.post(f"/api/cases/{case_id}/scan/start")
        assert start_resp.status_code == 200

        ws_msgs: list[dict[str, Any]] = []
        with client.websocket_connect(f"/ws/cases/{case_id}/progress") as ws:
            deadline = time.monotonic() + 60.0
            while time.monotonic() < deadline:
                msg = ws.receive_json()
                ws_msgs.append(msg)
                if msg["status"] in {"completed", "failed"}:
                    break

        assert ws_msgs
        final_msg = ws_msgs[-1]
        assert final_msg["status"] == "completed"
        assert final_msg["active_provider"] == "CPUExecutionProvider"
        assert final_msg["requested_provider"] == "NonExistentHardwareEP"
        assert final_msg["provider_fallback"] is True

        expected_demo_count = len(list(FIXTURES_DIR.glob("*.jpg")))
        assert expected_demo_count >= 19
        case_after = _wait_for_case_terminal(client, case_id)
        assert case_after["provider"] == "CPUExecutionProvider"
        assert case_after["total_files_scanned"] == expected_demo_count

        audit_logs = client.get(f"/api/cases/{case_id}/audit-logs").json()
        fallback_logs = [l for l in audit_logs if l["event_type"] == "provider_fallback"]
        assert len(fallback_logs) == 1
        details = json.loads(fallback_logs[0]["details_json"])
        assert details == {
            "requested_provider": "NonExistentHardwareEP",
            "active_provider": "CPUExecutionProvider",
        }


def test_export_openvino_int8_requires_real_dataset_yaml(tmp_path: Path) -> None:
    """ml/export_openvino.py explicitly refuses missing --data or coco8.yaml for INT8 calibration."""
    script_path = REPO_ROOT / "ml" / "export_openvino.py"
    spec = importlib.util.spec_from_file_location("export_openvino_mod", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    with pytest.raises(ValueError, match="explicit --data"):
        mod.validate_int8_calibration_yaml(None)

    with pytest.raises(ValueError, match="coco8.yaml"):
        mod.validate_int8_calibration_yaml(Path("coco8.yaml"))

    empty_yaml = tmp_path / "empty_data.yaml"
    empty_yaml.write_text("path: ./missing_dir\nval: images/val\n", encoding="utf-8")
    with pytest.raises(ValueError, match="No calibration images found"):
        mod.validate_int8_calibration_yaml(empty_yaml)
