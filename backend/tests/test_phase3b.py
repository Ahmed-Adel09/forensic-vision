"""Phase 3B tests: ONNX Stage 2 classifier, pipeline/report wiring, fallback, and Stage 2 crop builder."""

from __future__ import annotations

import csv
import importlib.util
import io
import json
import shutil
import struct
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from app.config import Settings
from app.engine.classifier import (
    NoOpStage2Classifier,
    OnnxStage2Classifier,
    crop_detection_rgb,
    load_stage2_classifier,
)
from app.engine.hashing import sha256_model
from app.main import create_app
from tests.test_e2e_pipeline import FIXTURES_DIR, MODEL_PATH, REPO_ROOT, _wait_for_case_terminal


# ----------------------------------------------------------------------
# Minimal pure-Python ONNX binary protobuf builder (zero external downloads)
# Builds: images (1, 3, 64, 64) -> GlobalAveragePool -> Flatten -> Gemm -> logits (1, 3)
# ----------------------------------------------------------------------


def _encode_varint(val: int) -> bytes:
    if val < 0:
        val += 1 << 64
    out = bytearray()
    while True:
        byte = val & 0x7F
        val >>= 7
        if val:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            break
    return bytes(out)


def _pb_varint(field_num: int, val: int) -> bytes:
    return _encode_varint((field_num << 3) | 0) + _encode_varint(val)


def _pb_bytes(field_num: int, payload: bytes) -> bytes:
    return _encode_varint((field_num << 3) | 2) + _encode_varint(len(payload)) + payload


def _pb_str(field_num: int, text: str) -> bytes:
    return _pb_bytes(field_num, text.encode("utf-8"))


def _make_value_info(name: str, shape: list[int], elem_type: int = 1) -> bytes:
    dims_pb = b"".join(_pb_bytes(1, _pb_varint(1, d)) for d in shape)
    tensor_type_pb = _pb_varint(1, elem_type) + _pb_bytes(2, dims_pb)
    type_proto_pb = _pb_bytes(1, tensor_type_pb)
    return _pb_str(1, name) + _pb_bytes(2, type_proto_pb)


def _make_float_tensor(name: str, arr: np.ndarray) -> bytes:
    f32 = np.ascontiguousarray(arr, dtype="<f4")
    dims_pb = b"".join(_pb_varint(1, int(d)) for d in f32.shape)
    raw = struct.pack(f"<{f32.size}f", *f32.ravel().tolist())
    return dims_pb + _pb_varint(2, 1) + _pb_str(8, name) + _pb_bytes(9, raw)


def _make_node(op_type: str, inputs: list[str], outputs: list[str], name: str) -> bytes:
    parts = [
        *(_pb_str(1, inp) for inp in inputs),
        *(_pb_str(2, out) for out in outputs),
        _pb_str(3, name),
        _pb_str(4, op_type),
    ]
    return b"".join(parts)


def write_synthetic_stage2_onnx(
    dest_path: Path,
    input_size: int = 64,
) -> Path:
    """Write a valid 3-class ONNX classifier: R->class 0, G->class 1, B->class 2."""
    # Weight matrix (3, 3): strong diagonal selects dominant RGB channel
    weights = np.array(
        [
            [6.0, -2.0, -2.0],
            [-2.0, 6.0, -2.0],
            [-2.0, -2.0, 6.0],
        ],
        dtype=np.float32,
    )
    bias = np.array([0.1, 0.0, 0.0], dtype=np.float32)

    nodes = [
        _make_node("GlobalAveragePool", ["images"], ["gap"], "gap_node"),
        _make_node("Flatten", ["gap"], ["flat"], "flatten_node"),
        _make_node("Gemm", ["flat", "W", "B"], ["logits"], "gemm_node"),
    ]
    initializers = [
        _make_float_tensor("W", weights),
        _make_float_tensor("B", bias),
    ]
    graph_pb = (
        b"".join(_pb_bytes(1, n) for n in nodes)
        + _pb_str(2, "synthetic_stage2_cls")
        + b"".join(_pb_bytes(5, init) for init in initializers)
        + _pb_bytes(11, _make_value_info("images", [1, 3, input_size, input_size]))
        + _pb_bytes(12, _make_value_info("logits", [1, 3]))
    )
    opset_pb = _pb_str(1, "") + _pb_varint(2, 13)
    model_pb = _pb_varint(1, 7) + _pb_bytes(7, graph_pb) + _pb_bytes(8, opset_pb)

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    dest_path.write_bytes(model_pb)
    return dest_path


def write_synthetic_stage2_artifacts(stage2_dir: Path) -> tuple[Path, Path]:
    """Create both synthetic `best.onnx` and companion `labels.json` inside `stage2_dir`."""
    onnx_path = write_synthetic_stage2_onnx(stage2_dir / "best.onnx", input_size=64)
    labels_path = stage2_dir / "labels.json"
    labels_path.write_text(
        json.dumps(
            {
                "classes": ["revolver", "kitchen_knife", "graphic_icon"],
                "input_size": 64,
                "mean": [0.0, 0.0, 0.0],
                "std": [1.0, 1.0, 1.0],
                "confidence_threshold": 0.25,
                "reject_classes": ["graphic_icon"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return onnx_path, labels_path


# ----------------------------------------------------------------------
# 1. Crop padding & boundary clamping tests
# ----------------------------------------------------------------------


def test_stage2_crop_padding_and_clamping() -> None:
    """crop_detection_rgb expands symmetrically by padding and clamps safely to image bounds."""
    img = np.zeros((100, 200, 3), dtype=np.uint8)

    # Interior box (50..150, 20..80) -> width=100, height=60; 10% pad -> x: 40..160, y: 14..86
    crop = crop_detection_rgb(img, (50.0, 20.0, 150.0, 80.0), padding=0.10)
    assert crop is not None
    assert crop.shape == (72, 120, 3)

    # Edge box touching (0, 0) and exceeding (200, 100) must clamp safely without IndexError
    clamped = crop_detection_rgb(img, (-5.0, -10.0, 210.0, 115.0), padding=0.25)
    assert clamped is not None
    assert clamped.shape == (100, 200, 3)

    # Tiny box at far corner (199, 99, 199.5, 99.5) still yields >= 1x1 valid crop
    corner = crop_detection_rgb(img, (199.0, 99.0, 200.0, 100.0), padding=0.10)
    assert corner is not None
    assert corner.shape[0] >= 1 and corner.shape[1] >= 1


# ----------------------------------------------------------------------
# 2. Direct OnnxStage2Classifier & reject_classes + fallback tests
# ----------------------------------------------------------------------


def test_onnx_stage2_classifier_predictions_and_fallback(tmp_path: Path) -> None:
    """Verify OnnxStage2Classifier inference, reject_classes flag, and NoOp fallback."""
    onnx_path, labels_path = write_synthetic_stage2_artifacts(tmp_path / "stage2")
    clf = OnnxStage2Classifier(
        model_path=onnx_path,
        labels_path=labels_path,
        crop_padding=0.10,
    )
    assert clf.is_active is True
    assert clf.model_sha256 == sha256_model(onnx_path)
    assert clf.class_names == ("revolver", "kitchen_knife", "graphic_icon")
    assert "graphic_icon" in clf.reject_classes

    # Red-dominant crop -> revolver (not rejected)
    red_img = np.zeros((100, 100, 3), dtype=np.uint8)
    red_img[:, :] = [230, 20, 20]
    res_red = clf.classify(red_img, (10.0, 10.0, 90.0, 90.0), "pistol")
    assert res_red is not None
    assert res_red.subtype == "revolver"
    assert res_red.confidence > 0.90
    assert res_red.is_rejected is False

    # Green-dominant crop -> kitchen_knife
    green_img = np.zeros((100, 100, 3), dtype=np.uint8)
    green_img[:, :] = [20, 230, 20]
    res_green = clf.classify(green_img, (10.0, 10.0, 90.0, 90.0), "knife")
    assert res_green is not None
    assert res_green.subtype == "kitchen_knife"
    assert res_green.confidence > 0.90
    assert res_green.is_rejected is False

    # Blue-dominant crop -> graphic_icon (flagged is_rejected=True)
    blue_img = np.zeros((100, 100, 3), dtype=np.uint8)
    blue_img[:, :] = [20, 20, 230]
    res_blue = clf.classify(blue_img, (10.0, 10.0, 90.0, 90.0), "pistol")
    assert res_blue is not None
    assert res_blue.subtype == "graphic_icon"
    assert res_blue.confidence > 0.90
    assert res_blue.is_rejected is True

    # Graceful fallback when Stage 2 artifacts are missing or disabled
    missing_clf = load_stage2_classifier(
        enabled=True,
        model_path=tmp_path / "does_not_exist" / "best.onnx",
        labels_path=tmp_path / "does_not_exist" / "labels.json",
    )
    assert isinstance(missing_clf, NoOpStage2Classifier)
    assert missing_clf.is_active is False
    assert missing_clf.model_sha256 is None

    disabled_clf = load_stage2_classifier(
        enabled=False,
        model_path=onnx_path,
        labels_path=labels_path,
    )
    assert isinstance(disabled_clf, NoOpStage2Classifier)
    assert disabled_clf.is_active is False


# ----------------------------------------------------------------------
# 3. End-to-end Stage 2 persistence, API filtering, WS telemetry & reports
# ----------------------------------------------------------------------


def test_stage2_end_to_end_persistence_filtering_and_reports(tmp_path: Path) -> None:
    """Wire synthetic Stage 2 ONNX into FastAPI app and verify DB, WS, filter, and CSV/JSON/HTML reports."""
    stage2_onnx, stage2_labels = write_synthetic_stage2_artifacts(tmp_path / "models_s2")
    expected_s2_sha = sha256_model(stage2_onnx)

    evidence_dir = tmp_path / "ev_stage2"
    evidence_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(FIXTURES_DIR / "pistol_00125.jpg", evidence_dir / "pistol_hit.jpg")
    shutil.copy2(FIXTURES_DIR / "coco128_000000000081.jpg", evidence_dir / "clean_scene.jpg")

    db_file = tmp_path / "cases" / "stage2_e2e.db"
    settings = Settings(
        cases_dir=tmp_path / "cases",
        database_url=f"sqlite:///{db_file.as_posix()}",
        default_model_path=MODEL_PATH,
        stage2_enabled=True,
        stage2_model_path=stage2_onnx,
        stage2_labels_path=stage2_labels,
        stage2_crop_padding=0.10,
        scan_workers=2,
        scan_queue_size=4,
    )
    app = create_app(settings)

    with TestClient(app) as client:
        create_resp = client.post(
            "/api/cases",
            json={
                "name": "Stage 2 E2E Verification",
                "investigator": "Det. Subtype",
                "target_path": str(evidence_dir),
                "confidence_threshold": 0.35,
            },
        )
        assert create_resp.status_code == 201
        case_obj = create_resp.json()
        case_id = case_obj["id"]
        assert case_obj["stage2_active"] is True
        assert case_obj["stage2_model_sha256"] == expected_s2_sha

        assert client.post(f"/api/cases/{case_id}/scan/start").status_code == 200

        ws_msgs: list[dict[str, Any]] = []
        with client.websocket_connect(f"/ws/cases/{case_id}/progress") as ws:
            deadline = time.monotonic() + 30.0
            while time.monotonic() < deadline:
                msg = ws.receive_json()
                ws_msgs.append(msg)
                if msg["status"] in {"completed", "failed"}:
                    break

        assert ws_msgs and ws_msgs[-1]["status"] == "completed"
        assert ws_msgs[-1]["stage2_active"] is True
        assert ws_msgs[-1]["stage2_model_sha256"] == expected_s2_sha

        done = _wait_for_case_terminal(client, case_id)
        assert done["total_files_scanned"] == 2
        assert done["total_flagged"] == 1

        # Verify persisted Stage 2 subtype & confidence on flagged detection
        flagged = client.get(
            f"/api/cases/{case_id}/evidence", params={"flagged_only": True}
        ).json()
        assert flagged["total"] == 1
        det = flagged["items"][0]["detections"][0]
        predicted_subtype = det["stage2_subtype"]
        assert predicted_subtype in {"revolver", "kitchen_knife", "graphic_icon"}
        assert isinstance(det["stage2_conf"], float) and 0.25 <= det["stage2_conf"] <= 1.0

        # Verify stage2_subtype API filter
        matched = client.get(
            f"/api/cases/{case_id}/evidence",
            params={"stage2_subtype": predicted_subtype},
        ).json()
        assert matched["total"] == 1
        assert matched["items"][0]["id"] == flagged["items"][0]["id"]

        unmatched = client.get(
            f"/api/cases/{case_id}/evidence",
            params={"stage2_subtype": "shotgun"},
        ).json()
        assert unmatched["total"] == 0

        # Verify audit_logs captured Stage 2 model SHA-256
        logs = client.get(f"/api/cases/{case_id}/audit-logs").json()
        started_logs = [l for l in logs if l["event_type"] == "scan_started"]
        assert len(started_logs) == 1
        started_details = json.loads(started_logs[0]["details_json"])
        assert started_details["stage2_active"] is True
        assert started_details["stage2_model_sha256"] == expected_s2_sha

        # Verify CSV, JSON, and HTML reports include Stage 2 subtype, conf, and model hash
        csv_resp = client.get(f"/api/cases/{case_id}/report", params={"format": "csv"})
        assert csv_resp.status_code == 200
        csv_rows = list(csv.DictReader(io.StringIO(csv_resp.text)))
        assert any(
            r["stage2_subtype"] == predicted_subtype
            and r["stage2_active"] == "True"
            and r["stage2_model_sha256"] == expected_s2_sha
            for r in csv_rows
        )

        json_report = client.get(
            f"/api/cases/{case_id}/report", params={"format": "json"}
        ).json()
        assert json_report["case"]["stage2_active"] is True
        assert json_report["case"]["stage2_model_sha256"] == expected_s2_sha
        flagged_report_items = [
            it for it in json_report["evidence_items"] if it["detections"]
        ]
        assert flagged_report_items[0]["detections"][0]["stage2_subtype"] == predicted_subtype

        html_body = client.get(
            f"/api/cases/{case_id}/report", params={"format": "html"}
        ).text
        assert expected_s2_sha in html_body
        assert predicted_subtype in html_body
        assert "http://" not in html_body and "https://" not in html_body


# ----------------------------------------------------------------------
# 4. ml/build_stage2_crops.py leakage-free unit test + notebook sanity
# ----------------------------------------------------------------------


def test_build_stage2_crops_zero_split_leakage(tmp_path: Path) -> None:
    """ml/build_stage2_crops.py produces zero source-image overlap across train/val/test."""
    script_path = REPO_ROOT / "ml" / "build_stage2_crops.py"
    spec = importlib.util.spec_from_file_location("build_stage2_crops_mod", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["build_stage2_crops_mod"] = mod
    spec.loader.exec_module(mod)

    src_images = tmp_path / "src_images"
    src_labels = tmp_path / "src_labels"
    src_images.mkdir(parents=True)
    src_labels.mkdir(parents=True)

    # Create 6 distinct fixture images, each containing 2 bounding boxes (12 total crops)
    fixture_files = sorted(FIXTURES_DIR.glob("*.jpg"))[:6]
    for idx, src_jpg in enumerate(fixture_files):
        dst_img = src_images / f"sample_{idx:02d}.jpg"
        shutil.copy2(src_jpg, dst_img)
        cls_a = idx % 2
        cls_b = (idx + 1) % 2
        (src_labels / f"sample_{idx:02d}.txt").write_text(
            f"{cls_a} 0.30 0.40 0.25 0.30\n{cls_b} 0.70 0.60 0.25 0.30\n",
            encoding="utf-8",
        )

    # Add an exact byte duplicate of sample_00.jpg to confirm SHA-256 deduplication
    shutil.copy2(src_images / "sample_00.jpg", src_images / "sample_00_dup.jpg")
    shutil.copy2(src_labels / "sample_00.txt", src_labels / "sample_00_dup.txt")

    # Add a transparent RGBA PNG to confirm neutral-gray alpha compositing parity
    rgba_arr = np.zeros((120, 120, 4), dtype=np.uint8)
    rgba_arr[30:90, 30:90] = [220, 210, 200, 255]
    rgba_path = src_images / "transparent_icon.png"
    Image.fromarray(rgba_arr, mode="RGBA").save(rgba_path, format="PNG")
    (src_labels / "transparent_icon.txt").write_text("0 0.50 0.50 0.90 0.90\n", encoding="utf-8")

    out_dir = tmp_path / "stage2_crops_out"
    summary = mod.build_stage2_crop_dataset(
        images_dir=src_images,
        labels_dir=src_labels,
        output_dir=out_dir,
        class_map={0: "semi_auto_pistol", 1: "kitchen_knife"},
        crop_padding=0.10,
        seed=42,
    )

    assert summary["zero_split_leakage_verified"] is True
    assert summary["skipped_duplicates"] == 1
    assert summary["source_images_used"] == 7
    assert summary["total_crops"] == 13  # 6*2 + 1

    # Independently parse crop_manifest.csv and verify zero source_sha256 leakage across splits
    split_shas: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    rgba_crop_rel: str | None = None
    with (out_dir / "crop_manifest.csv").open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            split_shas[row["split"]].add(row["source_sha256"])
            if row["source_image"] == "transparent_icon.png":
                rgba_crop_rel = row["crop_filename"]

    assert split_shas["train"] and split_shas["val"] and split_shas["test"]
    assert split_shas["train"].isdisjoint(split_shas["val"])
    assert split_shas["train"].isdisjoint(split_shas["test"])
    assert split_shas["val"].isdisjoint(split_shas["test"])

    # Verify transparent PNG crop composited transparent corner onto neutral gray (128,128,128), not black
    assert rgba_crop_rel is not None
    with Image.open(out_dir / rgba_crop_rel) as crop_im:
        corner_rgb = np.asarray(crop_im, dtype=np.uint8)[0, 0]
        assert all(115 <= int(c) <= 140 for c in corner_rgb), f"Expected neutral gray, got {corner_rgb}"


def test_ml_colab_notebooks_are_valid_json() -> None:
    """Verify Phase 3B & v1.1 Colab notebooks are valid nbformat v4 JSON documents."""
    for nb_name in (
        "train_stage1_v2.ipynb",
        "train_stage2_cls.ipynb",
        "build_openimages_long_gun.ipynb",
        "autolabel_long_gun_subtypes.ipynb",
        "merge_extra_shotgun.ipynb",
        "train_stage1_v3.ipynb",
        "train_stage2_v3.ipynb",
    ):
        nb_path = REPO_ROOT / "ml" / nb_name
        assert nb_path.is_file(), f"Missing notebook: {nb_path}"
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        assert nb.get("nbformat") == 4
        assert isinstance(nb.get("cells"), list) and len(nb["cells"]) >= 4
