"""Phase 4.1 verification tests: Stage 1 v2 dataset builder, COCO parser, synthetic icons, and dynamic classes."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import yaml
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from app.config import Settings
from app.main import create_app
from tests.test_phase3b import _pb_bytes, _pb_str, write_synthetic_stage2_onnx

REPO_ROOT = Path(__file__).resolve().parents[2]
PREP_SCRIPT_PATH = REPO_ROOT / "ml" / "prepare_v2_dataset.py"
NOTEBOOK_PATH = REPO_ROOT / "ml" / "train_stage1_v2.ipynb"
DEFAULT_STAGE1_MODEL = REPO_ROOT / "models" / "stage1" / "best.onnx"


def _load_prepare_v2_module():
    """Dynamically load ml/prepare_v2_dataset.py with Python 3.12 dataclass registration."""
    mod_name = "forensic_vision_prepare_v2_dataset_test"
    spec = importlib.util.spec_from_file_location(mod_name, str(PREP_SCRIPT_PATH))
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = module
    spec.loader.exec_module(module)
    return module


def _make_rgb_image(path: Path, color: tuple[int, int, int], seed_val: int, size=(160, 120)) -> None:
    """Create a unique deterministic RGB image so every fixture has a distinct SHA-256."""
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", size, color)
    draw = ImageDraw.Draw(img)
    draw.rectangle([10 + (seed_val % 30), 10, 80 + (seed_val % 30), 90], fill=(255 - color[0], color[1], 40))
    draw.line([(0, seed_val % size[1]), (size[0], (seed_val * 7) % size[1])], fill=(250, 250, 250), width=3)
    img.save(path)


def _make_rgba_image(path: Path, seed_val: int, size=(160, 160)) -> None:
    """Create a transparent RGBA PNG fixture."""
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGBA", size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    draw.ellipse([30, 30, 130, 130], fill=(220, 40, 40, 255))
    draw.rectangle([50 + (seed_val % 15), 50, 110, 110], fill=(30, 180, 240, 200))
    img.save(path, format="PNG")


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _create_tiny_stage1_v2_onnx(dest_path: Path) -> Path:
    """Create a minimal valid ONNX graph with Stage 1 v2 metadata (0:handgun, 1:long_gun, 2:bladed_weapon)."""
    write_synthetic_stage2_onnx(dest_path, input_size=64)
    # Append ModelProto field 14 (metadata_props: repeated StringStringEntryProto { key=1, value=2 })
    meta_entry = _pb_str(1, "names") + _pb_str(
        2, "{0: 'handgun', 1: 'long_gun', 2: 'bladed_weapon'}"
    )
    existing = dest_path.read_bytes()
    dest_path.write_bytes(existing + _pb_bytes(14, meta_entry))
    return dest_path


def test_remap_base_dataset_and_optional_long_gun_zero_leakage(tmp_path: Path) -> None:
    """Verify pistol/knife -> handgun/bladed_weapon remap, split preservation, and long_gun merge."""
    prep = _load_prepare_v2_module()

    # Build a synthetic v1 base dataset with train, val, test splits + an RGBA image + a cross-split duplicate
    base_dir = tmp_path / "base_v1"
    base_dir.mkdir(parents=True, exist_ok=True)
    (base_dir / "data.yaml").write_text(
        "path: .\ntrain: images/train\nval: images/val\ntest: images/test\n\nnames:\n  0: pistol\n  1: knife\n",
        encoding="utf-8",
    )

    samples = [
        ("train", "pistol_t1.jpg", "0 0.50 0.50 0.30 0.25\n", (40, 60, 80), 1),
        ("train", "knife_t2.png", "1 0.45 0.55 0.20 0.40\n", (80, 40, 60), 2),  # RGBA below
        ("train", "neg_t3.jpg", "", (100, 110, 120), 3),
        ("val", "pistol_v1.jpg", "0 0.40 0.40 0.25 0.25\n1 0.70 0.70 0.15 0.20\n", (60, 90, 50), 4),
        ("test", "knife_te1.jpg", "1 0.52 0.48 0.22 0.38\n", (120, 70, 50), 5),
    ]
    for split, fname, lbl_text, color, seed_val in samples:
        img_path = base_dir / "images" / split / fname
        lbl_path = base_dir / "labels" / split / f"{Path(fname).stem}.txt"
        lbl_path.parent.mkdir(parents=True, exist_ok=True)
        if fname == "knife_t2.png":
            _make_rgba_image(img_path, seed_val=seed_val)
        else:
            _make_rgb_image(img_path, color=color, seed_val=seed_val)
        lbl_path.write_text(lbl_text, encoding="utf-8")

    # Deliberately copy pistol_t1.jpg into val to verify cross-split SHA-256 deduplication blocks leakage
    dup_val_img = base_dir / "images" / "val" / "dup_of_train.jpg"
    dup_val_img.write_bytes((base_dir / "images" / "train" / "pistol_t1.jpg").read_bytes())
    (base_dir / "labels" / "val" / "dup_of_train.txt").write_text("0 0.50 0.50 0.30 0.25\n", encoding="utf-8")

    # 1. Run WITHOUT --long-gun-dir
    out_no_lg = tmp_path / "out_no_lg"
    summary_no_lg = prep.prepare_v2_dataset(
        output_dir=out_no_lg,
        base_dataset=base_dir,
        long_gun_dir=None,
        synthetic_icons=0,
        seed=42,
    )

    assert summary_no_lg["zero_split_leakage_verified"] is True
    assert summary_no_lg["total_images"] == 5  # duplicate skipped cleanly
    assert summary_no_lg["processing_stats"]["skipped_duplicates"] == 1
    assert summary_no_lg["processing_stats"]["alpha_composited_images"] == 1
    assert summary_no_lg["overall_class_instances"] == {
        "handgun": 2,
        "long_gun": 0,
        "bladed_weapon": 3,
    }
    assert summary_no_lg["splits"]["train"]["total_images"] == 3
    assert summary_no_lg["splits"]["val"]["total_images"] == 1
    assert summary_no_lg["splits"]["test"]["total_images"] == 1
    assert any("long-gun-dir" in note for note in summary_no_lg["notes"])

    # Verify data.yaml strictly matches dataset_spec.md
    parsed_yaml = yaml.safe_load((out_no_lg / "data.yaml").read_text(encoding="utf-8"))
    assert parsed_yaml["names"] == {0: "handgun", 1: "long_gun", 2: "bladed_weapon"}

    # Verify RGBA image was composited onto neutral gray (128, 128, 128) RGB
    composited_knife = out_no_lg / "images" / "train" / "base_knife_t2.png"
    assert composited_knife.is_file()
    with Image.open(composited_knife) as img:
        assert img.mode == "RGB"
        assert img.getpixel((0, 0)) == (128, 128, 128)

    # Verify val image boxes were remapped: 0 -> 0 (handgun), 1 -> 2 (bladed_weapon)
    val_lbl_lines = (out_no_lg / "labels" / "val" / "base_pistol_v1.txt").read_text(encoding="utf-8").strip().splitlines()
    assert [int(line.split()[0]) for line in val_lbl_lines] == [0, 2]

    # 2. Run WITH an unsplit --long-gun-dir + --zip-output
    lg_dir = tmp_path / "raw_long_guns"
    for i in range(8):
        img_p = lg_dir / f"rifle_{i:02d}.jpg"
        _make_rgb_image(img_p, color=(30 + i * 10, 50, 90), seed_val=100 + i)
        # Deliberately use arbitrary source class IDs (0 and 4); all must remap to 1: long_gun
        src_cls = 0 if i % 2 == 0 else 4
        img_p.with_suffix(".txt").write_text(f"{src_cls} 0.50 0.50 0.60 0.20\n", encoding="utf-8")

    out_with_lg = tmp_path / "out_with_lg"
    zip_out = tmp_path / "stage1_v2_test.zip"
    summary_lg = prep.prepare_v2_dataset(
        output_dir=out_with_lg,
        base_dataset=base_dir,
        long_gun_dir=lg_dir,
        synthetic_icons=0,
        zip_output=zip_out,
        seed=42,
    )

    assert summary_lg["zero_split_leakage_verified"] is True
    assert summary_lg["overall_class_instances"]["long_gun"] == 8
    assert summary_lg["overall_class_instances"]["handgun"] == 2
    assert summary_lg["overall_class_instances"]["bladed_weapon"] == 3
    assert summary_lg["total_images"] == 13

    # Verify every long_gun label has class ID 1 and zero SHA-256 overlap across splits
    split_shas: dict[str, set[str]] = {}
    lg_label_count = 0
    for split in ("train", "val", "test"):
        imgs = list((out_with_lg / "images" / split).glob("*"))
        split_shas[split] = {_file_sha256(p) for p in imgs}
        for lbl in (out_with_lg / "labels" / split).glob("longgun_*.txt"):
            lines = [ln for ln in lbl.read_text(encoding="utf-8").splitlines() if ln.strip()]
            assert len(lines) == 1
            assert lines[0].startswith("1 ")
            lg_label_count += 1

    assert lg_label_count == 8
    assert split_shas["train"].isdisjoint(split_shas["val"])
    assert split_shas["train"].isdisjoint(split_shas["test"])
    assert split_shas["val"].isdisjoint(split_shas["test"])

    # Verify zip archive structure
    assert zip_out.is_file()
    with zipfile.ZipFile(zip_out, "r") as zf:
        names = set(zf.namelist())
        assert "data.yaml" in names
        assert "dataset_summary.json" in names
        assert any(n.startswith("images/train/") for n in names)


def test_synthetic_icon_hard_negatives_generation(tmp_path: Path) -> None:
    """Verify programmatic flat-icon hard negatives emit valid 3-channel RGB images & empty labels."""
    prep = _load_prepare_v2_module()
    out_dir = tmp_path / "synth_only"

    summary = prep.prepare_v2_dataset(
        output_dir=out_dir,
        base_dataset=None,
        long_gun_dir=None,
        synthetic_icons=36,
        seed=123,
    )

    assert summary["zero_split_leakage_verified"] is True
    assert summary["total_images"] == 36
    assert summary["total_positive_images"] == 0
    assert summary["total_negative_images"] == 36
    assert summary["negative_percentage"] == 100.0
    assert summary["source_buckets"]["synthetic_icon"] == 36
    assert "neutral_gray" in summary["synthetic_icon_stats"]["backgrounds"]
    assert len(summary["synthetic_icon_stats"]["kinds"]) >= 4

    checked = 0
    for split in ("train", "val", "test"):
        img_paths = sorted((out_dir / "images" / split).glob("*"))
        for img_path in img_paths:
            lbl_path = out_dir / "labels" / split / f"{img_path.stem}.txt"
            assert lbl_path.is_file()
            assert lbl_path.read_text(encoding="utf-8") == ""

            with Image.open(img_path) as img:
                assert img.mode == "RGB"
                assert 128 <= img.width <= 640
                assert 128 <= img.height <= 640
                arr = np.asarray(img)
                assert arr.ndim == 3 and arr.shape[2] == 3
            checked += 1

    assert checked == 36


def test_coco_annotation_parser_excludes_knife_and_prioritizes_confusers(tmp_path: Path) -> None:
    """Verify mock COCO val2017 parser strictly excludes knife (id 49) and prioritizes handheld confusers."""
    prep = _load_prepare_v2_module()

    mock_coco = {
        "categories": [
            {"id": 1, "name": "person"},
            {"id": 44, "name": "bottle"},
            {"id": 49, "name": "knife"},
            {"id": 62, "name": "chair"},
            {"id": 75, "name": "remote"},
            {"id": 77, "name": "cell phone"},
            {"id": 87, "name": "scissors"},
        ],
        "images": [
            {"id": 1, "file_name": "000001_knife_only.jpg"},
            {"id": 2, "file_name": "000002_knife_and_phone.jpg"},
            {"id": 3, "file_name": "000003_phone_and_remote.jpg"},
            {"id": 4, "file_name": "000004_scissors.jpg"},
            {"id": 5, "file_name": "000005_bottle.jpg"},
            {"id": 6, "file_name": "000006_person_room.jpg"},
            {"id": 7, "file_name": "000007_chair_office.jpg"},
            {"id": 8, "file_name": "000008_empty_street.jpg"},
        ],
        "annotations": [
            {"id": 101, "image_id": 1, "category_id": 49},  # knife -> EXCLUDE
            {"id": 102, "image_id": 2, "category_id": 49},  # knife -> EXCLUDE even with confusers
            {"id": 103, "image_id": 2, "category_id": 77},  # cell phone
            {"id": 104, "image_id": 2, "category_id": 87},  # scissors
            {"id": 105, "image_id": 3, "category_id": 77},  # cell phone
            {"id": 106, "image_id": 3, "category_id": 75},  # remote (2 distinct confusers -> top rank)
            {"id": 107, "image_id": 4, "category_id": 87},  # scissors
            {"id": 108, "image_id": 5, "category_id": 44},  # bottle
            {"id": 109, "image_id": 6, "category_id": 1},   # person
            {"id": 110, "image_id": 7, "category_id": 62},  # chair
        ],
    }

    coco_json = tmp_path / "instances_val2017.json"
    coco_json.write_text(json.dumps(mock_coco), encoding="utf-8")

    selected, stats = prep.select_coco_hard_negatives(coco_json, limit=4, seed=42)
    selected_ids = [rec["id"] for rec in selected]

    # Strict knife exclusion (both knife-only and knife+confuser images excluded)
    assert 1 not in selected_ids
    assert 2 not in selected_ids
    assert stats["excluded_knife_images"] == 2

    # All 3 non-knife handheld confuser images MUST appear first, followed by 1 scene image
    assert len(selected) == 4
    assert stats["selected_handheld_confusers"] == 3
    assert stats["selected_scenes"] == 1
    assert selected[0]["id"] == 3  # highest confuser diversity (cell phone + remote)
    assert set(selected_ids[:3]) == {3, 4, 5}
    assert selected_ids[3] in {6, 7, 8}

    # Verify end-to-end ingestion into dataset with empty labels & zero knife images
    coco_imgs_dir = tmp_path / "val2017"
    for idx, img_meta in enumerate(mock_coco["images"], start=1):
        _make_rgb_image(
            coco_imgs_dir / img_meta["file_name"],
            color=(20 * idx, 80, 140),
            seed_val=300 + idx,
        )

    out_dir = tmp_path / "coco_ds"
    summary = prep.prepare_v2_dataset(
        output_dir=out_dir,
        base_dataset=None,
        coco_images_dir=coco_imgs_dir,
        coco_instances_json=coco_json,
        coco_limit=4,
        synthetic_icons=0,
        seed=42,
    )
    assert summary["total_images"] == 4
    assert summary["total_negative_images"] == 4
    assert summary["source_buckets"]["coco_handheld_confuser"] == 3
    assert summary["source_buckets"]["coco_scene"] == 1
    written_names = [p.name for p in (out_dir / "images").rglob("*") if p.is_file()]
    assert not any("knife" in name for name in written_names)
    for lbl in (out_dir / "labels").rglob("*.txt"):
        assert lbl.read_text(encoding="utf-8") == ""


def test_health_endpoint_returns_dynamic_stage1_classes_and_notebook_valid(tmp_path: Path) -> None:
    """Verify /api/health exposes stage1_classes from the loaded ONNX model and notebook is valid."""
    assert DEFAULT_STAGE1_MODEL.is_file(), f"Missing Stage 1 model at {DEFAULT_STAGE1_MODEL}"

    test_settings = Settings(
        cases_dir=tmp_path / "cases",
        database_url=f"sqlite:///{(tmp_path / 'cases' / 'test_health.db').as_posix()}",
        default_model_path=DEFAULT_STAGE1_MODEL,
        stage2_enabled=False,
    )
    app = create_app(test_settings)
    with TestClient(app) as client:
        resp = client.get("/api/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"
        assert body["stage1_classes"] == ["handgun", "long_gun", "bladed_weapon"]
        assert body["stage2_active"] is False

    # Also verify dynamic 3-class ONNX model support through /api/health
    v2_onnx = _create_tiny_stage1_v2_onnx(tmp_path / "tiny_v2.onnx")
    v2_settings = Settings(
        cases_dir=tmp_path / "cases_v2",
        database_url=f"sqlite:///{(tmp_path / 'cases_v2' / 'test_health_v2.db').as_posix()}",
        default_model_path=v2_onnx,
        stage2_enabled=False,
    )
    v2_app = create_app(v2_settings)
    with TestClient(v2_app) as client:
        resp = client.get("/api/health")
        assert resp.status_code == 200
        assert resp.json()["stage1_classes"] == ["handgun", "long_gun", "bladed_weapon"]

    # Validate updated Colab notebook JSON & prepare_v2_dataset.py integration
    nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    full_source = "\n".join("".join(cell.get("source", [])) for cell in nb["cells"])
    assert "prepare_v2_dataset.py" in full_source
    assert "--download-coco-val" in full_source
    assert "prebuilt_zip" in full_source
    assert "build_on_colab" in full_source
