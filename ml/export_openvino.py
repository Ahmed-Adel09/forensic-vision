#!/usr/bin/env python3
"""Standalone utility for exporting Stage 1 YOLO weights to OpenVINO IR (FP32 / FP16 / INT8).

IMPORTANT — Keep `backend/.venv` lightweight!
Install OpenVINO export dependencies in a SEPARATE ML virtual environment (e.g., `ml/.venv`):
    python -m venv ml/.venv
    ml/.venv/Scripts/pip install "ultralytics[export-openvino]"

(`ultralytics[export-openvino]` pulls in `ultralytics`, `openvino`, and `nncf`.)

Example usage (FP16 OpenVINO IR):
    python ml/export_openvino.py --weights models/stage1/best.pt --half --output-dir models/stage1/openvino_fp16

Example usage (INT8 post-training quantization — requires a real weapon calibration dataset YAML):
    python ml/export_openvino.py --weights models/stage1/best.pt --int8 --data ml/data.yaml --output-dir models/stage1/openvino_int8
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"})
DISALLOWED_CALIBRATION_YAMLS = frozenset({"coco8.yaml", "coco128.yaml"})


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute streaming SHA-256 hex digest for a file."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def validate_int8_calibration_yaml(data_yaml: Path | None) -> Path:
    """Ensure INT8 quantization explicitly points to a real, populated dataset YAML.

    Ultralytics silently falls back to `coco8.yaml` when `data` is omitted or invalid,
    which severely degrades accuracy on custom forensic weapon classes (`pistol`, `knife`).
    """
    if data_yaml is None:
        raise ValueError(
            "INT8 export requires an explicit --data <dataset.yaml> pointing to a real "
            "weapon calibration dataset. Omitting --data causes Ultralytics to fall back "
            "to coco8.yaml, which degrades pistol/knife accuracy."
        )

    if data_yaml.name.lower() in DISALLOWED_CALIBRATION_YAMLS:
        raise ValueError(
            f"Refusing to calibrate weapon INT8 quantization on '{data_yaml.name}'. "
            "Provide a real weapon dataset YAML (e.g., ml/data.yaml populated via ml/prepare_dataset.py)."
        )

    resolved = data_yaml.expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(
            f"INT8 calibration dataset YAML not found: {resolved}. "
            "Provide an existing weapon dataset YAML via --data."
        )

    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError(
            "PyYAML is required to validate --data YAML before INT8 export."
        ) from exc

    parsed = yaml.safe_load(resolved.read_text(encoding="utf-8"))
    if not isinstance(parsed, dict):
        raise ValueError(f"Calibration YAML must be a mapping: {resolved}")

    raw_root = parsed.get("path")
    base_dir = resolved.parent
    if raw_root:
        root_candidate = Path(str(raw_root))
        dataset_root = (
            root_candidate.resolve()
            if root_candidate.is_absolute()
            else (base_dir / root_candidate).resolve()
        )
    else:
        dataset_root = base_dir

    split_key = "val" if parsed.get("val") else ("train" if parsed.get("train") else None)
    if split_key is None:
        raise ValueError(
            f"Calibration YAML {resolved} must define a 'val' (or 'train') image split."
        )

    split_value = parsed[split_key]
    split_entries = split_value if isinstance(split_value, list) else [split_value]

    found_images = 0
    checked_paths: list[str] = []
    for entry in split_entries:
        entry_path = Path(str(entry))
        target = (
            entry_path.resolve()
            if entry_path.is_absolute()
            else (dataset_root / entry_path).resolve()
        )
        checked_paths.append(str(target))
        if target.is_dir():
            for p in target.rglob("*"):
                if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS:
                    found_images += 1
                    if found_images >= 1:
                        break
        elif target.is_file():
            # Ultralytics also supports a .txt manifest listing image paths
            lines = [ln.strip() for ln in target.read_text(encoding="utf-8").splitlines() if ln.strip()]
            found_images += len(lines)
        if found_images >= 1:
            break

    if found_images == 0:
        raise ValueError(
            f"No calibration images found for '{split_key}' split in {resolved} "
            f"(checked: {', '.join(checked_paths)}). Prepare your weapon dataset first "
            "so INT8 calibration does not degrade accuracy or fall back to coco8.yaml."
        )

    return resolved


def parse_args() -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description=(
            "Export a YOLO .pt checkpoint to OpenVINO IR (FP32 / FP16 / INT8). "
            'Requires a separate ML environment with `pip install "ultralytics[export-openvino]"`.'
        )
    )
    parser.add_argument(
        "--weights",
        type=Path,
        default=repo_root / "models" / "stage1" / "best.pt",
        help="Path to source YOLO .pt weights (default: models/stage1/best.pt).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=repo_root / "models" / "stage1" / "best_openvino_model",
        help="Destination directory for exported OpenVINO IR artifacts.",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Square input image resolution (default: 640).",
    )
    parser.add_argument(
        "--half",
        action="store_true",
        help="Export FP16 OpenVINO IR weights (ignored when --int8 is set).",
    )
    parser.add_argument(
        "--int8",
        action="store_true",
        help=(
            "Enable NNCF INT8 post-training quantization (`quantize=8`). "
            "Explicitly requires --data pointing to a real weapon dataset YAML."
        ),
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=None,
        help=(
            "Explicit dataset YAML used for INT8 calibration (required with --int8; "
            "no silent fallback to coco8.yaml)."
        ),
    )
    parser.add_argument(
        "--dynamic",
        action="store_true",
        help="Allow dynamic batch/input shapes in exported OpenVINO IR.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    if not args.weights.is_file():
        print(f"[ERROR] Source weights not found: {args.weights}", file=sys.stderr)
        return 1

    validated_data_yaml: Path | None = None
    if args.int8:
        try:
            validated_data_yaml = validate_int8_calibration_yaml(args.data)
        except (ValueError, FileNotFoundError, RuntimeError) as exc:
            print(f"[ERROR] {exc}", file=sys.stderr)
            return 1

    try:
        from ultralytics import YOLO  # type: ignore[import-not-found]
    except ImportError as exc:
        print(
            "[ERROR] Missing optional ML export dependencies.\n"
            "Install them in a SEPARATE ML virtual environment (keep backend/.venv lightweight):\n"
            '    python -m venv ml/.venv\n'
            '    ml/.venv/Scripts/pip install "ultralytics[export-openvino]"\n'
            "(This includes ultralytics, openvino, and nncf for INT8 quantization.)",
            file=sys.stderr,
        )
        print(f"Import error: {exc}", file=sys.stderr)
        return 2

    print(f"[INFO] Loading weights: {args.weights}")
    model = YOLO(str(args.weights))

    export_kwargs: dict[str, object] = {
        "format": "openvino",
        "imgsz": args.imgsz,
        "dynamic": args.dynamic,
    }
    if args.int8 and validated_data_yaml is not None:
        export_kwargs["quantize"] = 8
        export_kwargs["data"] = str(validated_data_yaml)
        precision = "INT8"
    elif args.half:
        export_kwargs["half"] = True
        precision = "FP16"
    else:
        precision = "FP32"

    print(f"[INFO] Exporting OpenVINO IR ({precision}, imgsz={args.imgsz})...")
    try:
        exported_dir = Path(model.export(**export_kwargs)).resolve()
    except (SyntaxError, TypeError) as exc:
        # Backward compatibility for older Ultralytics releases using `int8=True`
        if args.int8 and "quantize" in str(exc):
            export_kwargs.pop("quantize", None)
            export_kwargs["int8"] = True
            exported_dir = Path(model.export(**export_kwargs)).resolve()
        else:
            raise

    target_dir = args.output_dir.resolve()
    if exported_dir != target_dir:
        if target_dir.exists():
            shutil.rmtree(target_dir)
        target_dir.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(exported_dir), str(target_dir))

    xml_files = sorted(target_dir.glob("*.xml"))
    bin_files = sorted(target_dir.glob("*.bin"))
    manifest = {
        "exported_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source_weights": str(args.weights.resolve()),
        "source_sha256": sha256_file(args.weights),
        "precision": precision,
        "calibration_data": str(validated_data_yaml) if validated_data_yaml else None,
        "imgsz": args.imgsz,
        "dynamic": args.dynamic,
        "artifacts": {
            p.name: {"size_bytes": p.stat().st_size, "sha256": sha256_file(p)}
            for p in [*xml_files, *bin_files]
        },
    }
    manifest_path = target_dir / "export_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(f"[OK] Exported OpenVINO artifacts to: {target_dir}")
    print(f"[OK] Wrote integrity manifest to: {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
