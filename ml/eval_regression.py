#!/usr/bin/env python3
"""Side-by-side ONNX regression evaluator comparing baseline vs. candidate Stage 1 models.

Reuses the exact FastAPI backend ingestion, archive/OOXML extraction, neutral-gray alpha
compositing, and Stage1Detector preprocessing (`extractors.py`, `ingest.py`, `detector.py`)
so holdout metrics match production inference 1:1.

Example usage:
    python ml/eval_regression.py \
        --baseline models/stage1/best.onnx \
        --candidate models/stage1_v2/best.onnx \
        --positives-dir holdout/positives \
        --negatives-dir holdout/negatives \
        --icons-dir holdout/office_icons \
        --output cases/regression_eval.json
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ML_DIR = Path(__file__).resolve().parent
REPO_ROOT = ML_DIR.parent
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import numpy as np

from app.engine.detector import Stage1Detector
from app.engine.extractors import (
    ALPHA_COMPOSITE_BG_RGB,
    decode_image_with_metadata,
    iter_video_frames,
    iter_zip_images,
)
from app.engine.hashing import sha256_model
from app.engine.ingest import iter_evidence_files


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    rank = (pct / 100.0) * (len(sorted_vals) - 1)
    lo = int(rank)
    hi = min(lo + 1, len(sorted_vals) - 1)
    return sorted_vals[lo] + (rank - lo) * (sorted_vals[hi] - sorted_vals[lo])


def _load_bucket_images(folder: Path, video_fps: float = 1.0) -> list[tuple[str, np.ndarray]]:
    """Decode every image, ZIP/OOXML member, and video frame under `folder` using backend extractors."""
    samples: list[tuple[str, np.ndarray]] = []
    for disc in iter_evidence_files(folder):
        rel = str(disc.path.relative_to(folder))
        if disc.category == "image":
            try:
                dec = decode_image_with_metadata(
                    disc.path.read_bytes(), alpha_bg_rgb=ALPHA_COMPOSITE_BG_RGB
                )
                samples.append((rel, dec.image_rgb))
            except Exception:
                continue
        elif disc.category == "archive":
            for member in iter_zip_images(
                disc.path, container_extension_mismatch=disc.extension_mismatch
            ):
                try:
                    dec = decode_image_with_metadata(
                        member.raw_bytes, alpha_bg_rgb=ALPHA_COMPOSITE_BG_RGB
                    )
                    samples.append((f"{rel}::{member.member_path}", dec.image_rgb))
                except Exception:
                    continue
        elif disc.category == "video":
            for frame in iter_video_frames(disc.path, sample_fps=video_fps):
                samples.append((f"{rel}@{frame.frame_timestamp_ms}ms", frame.image_rgb))
    return samples


def evaluate_model_on_buckets(
    model_path: Path,
    buckets: dict[str, list[tuple[str, np.ndarray]]],
    conf_threshold: float,
    provider: str = "CPUExecutionProvider",
) -> dict[str, Any]:
    """Run one Stage 1 ONNX model over all decoded holdout buckets and compute summary metrics."""
    detector = Stage1Detector(model_path=model_path, provider=provider)
    all_latencies: list[float] = []
    bucket_reports: dict[str, dict[str, Any]] = {}

    # Warmup on first available image so latency reflects steady state
    for samples in buckets.values():
        if samples:
            detector.detect(samples[0][1], conf_threshold=conf_threshold)
            break

    for bucket_name, samples in buckets.items():
        flagged_items = 0
        total_dets = 0
        bucket_latencies: list[float] = []
        class_counts: dict[str, int] = {}
        flagged_examples: list[dict[str, Any]] = []

        for label, img_rgb in samples:
            dets, infer_ms = detector.detect(img_rgb, conf_threshold=conf_threshold)
            bucket_latencies.append(infer_ms)
            all_latencies.append(infer_ms)
            if dets:
                flagged_items += 1
                total_dets += len(dets)
                for d in dets:
                    class_counts[d.class_name] = class_counts.get(d.class_name, 0) + 1
                if len(flagged_examples) < 25:
                    flagged_examples.append(
                        {
                            "item": label,
                            "top_class": dets[0].class_name,
                            "top_conf": round(dets[0].confidence, 4),
                            "num_detections": len(dets),
                        }
                    )

        n_items = len(samples)
        hit_rate = (flagged_items / n_items) if n_items > 0 else 0.0
        sorted_bl = sorted(bucket_latencies)
        bucket_reports[bucket_name] = {
            "total_items": n_items,
            "flagged_items": flagged_items,
            "hit_rate": round(hit_rate, 4),
            "total_detections": total_dets,
            "class_counts": class_counts,
            "mean_ms": round(statistics.fmean(sorted_bl), 3) if sorted_bl else 0.0,
            "flagged_examples": flagged_examples,
        }

    sorted_all = sorted(all_latencies)
    return {
        "model_path": str(model_path.resolve()),
        "model_sha256": sha256_model(model_path),
        "requested_provider": provider,
        "active_provider": detector.active_provider,
        "class_names": {str(k): v for k, v in detector.class_names.items()},
        "total_inferences": len(sorted_all),
        "mean_ms": round(statistics.fmean(sorted_all), 3) if sorted_all else 0.0,
        "median_ms": round(statistics.median(sorted_all), 3) if sorted_all else 0.0,
        "p95_ms": round(_percentile(sorted_all, 95.0), 3) if sorted_all else 0.0,
        "buckets": bucket_reports,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare baseline vs. candidate Stage 1 ONNX models using production preprocessing."
    )
    parser.add_argument("--baseline", type=Path, required=True, help="Path to baseline Stage 1 ONNX model.")
    parser.add_argument("--candidate", type=Path, required=True, help="Path to candidate Stage 1 ONNX model.")
    parser.add_argument("--positives-dir", type=Path, default=None, help="Holdout folder of true weapon images/containers.")
    parser.add_argument("--negatives-dir", type=Path, default=None, help="Holdout folder of clean/confuser negative scenes.")
    parser.add_argument("--icons-dir", type=Path, default=None, help="Holdout folder of UI/slide icons or Office decks.")
    parser.add_argument("--conf", type=float, default=0.35, help="Confidence threshold (default: 0.35).")
    parser.add_argument("--provider", type=str, default="CPUExecutionProvider", help="ONNX Runtime provider.")
    parser.add_argument("--video-fps", type=float, default=1.0, help="Video sampling FPS (default: 1.0).")
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "cases" / "regression_eval.json",
        help="Output JSON report path (default: cases/regression_eval.json).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.baseline.is_file():
        print(f"[ERROR] Baseline model not found: {args.baseline}", file=sys.stderr)
        return 1
    if not args.candidate.is_file():
        print(f"[ERROR] Candidate model not found: {args.candidate}", file=sys.stderr)
        return 1

    bucket_paths: dict[str, Path] = {}
    if args.positives_dir:
        bucket_paths["positives"] = args.positives_dir.resolve()
    if args.negatives_dir:
        bucket_paths["negatives"] = args.negatives_dir.resolve()
    if args.icons_dir:
        bucket_paths["icons"] = args.icons_dir.resolve()

    if not bucket_paths:
        print(
            "[ERROR] Provide at least one holdout folder (--positives-dir, --negatives-dir, or --icons-dir).",
            file=sys.stderr,
        )
        return 1

    buckets: dict[str, list[tuple[str, np.ndarray]]] = {}
    for name, folder in bucket_paths.items():
        if not folder.is_dir():
            print(f"[ERROR] Holdout folder not found ({name}): {folder}", file=sys.stderr)
            return 1
        buckets[name] = _load_bucket_images(folder, video_fps=args.video_fps)

    baseline_res = evaluate_model_on_buckets(
        model_path=args.baseline,
        buckets=buckets,
        conf_threshold=args.conf,
        provider=args.provider,
    )
    candidate_res = evaluate_model_on_buckets(
        model_path=args.candidate,
        buckets=buckets,
        conf_threshold=args.conf,
        provider=args.provider,
    )

    deltas: dict[str, Any] = {
        "mean_ms_delta": round(candidate_res["mean_ms"] - baseline_res["mean_ms"], 3),
        "p95_ms_delta": round(candidate_res["p95_ms"] - baseline_res["p95_ms"], 3),
    }
    for name in buckets:
        b_flag = baseline_res["buckets"][name]["flagged_items"]
        c_flag = candidate_res["buckets"][name]["flagged_items"]
        deltas[f"{name}_flagged_delta"] = c_flag - b_flag

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "conf_threshold": args.conf,
        "provider": args.provider,
        "holdout_folders": {k: str(v) for k, v in bucket_paths.items()},
        "baseline": baseline_res,
        "candidate": candidate_res,
        "deltas": deltas,
    }

    output_path = args.output.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("=" * 88)
    print("  Forensic Vision AI — Stage 1 ONNX Regression Evaluation")
    print("=" * 88)
    print(f"  Baseline  : {baseline_res['model_path']} (sha256={baseline_res['model_sha256'][:12]}...)")
    print(f"  Candidate : {candidate_res['model_path']} (sha256={candidate_res['model_sha256'][:12]}...)")
    print(f"  Latency   : mean {baseline_res['mean_ms']:.2f} ms -> {candidate_res['mean_ms']:.2f} ms (delta {deltas['mean_ms_delta']:+.2f} ms)")
    print(f"              p95  {baseline_res['p95_ms']:.2f} ms -> {candidate_res['p95_ms']:.2f} ms (delta {deltas['p95_ms_delta']:+.2f} ms)")
    print("-" * 88)
    for name in buckets:
        b = baseline_res["buckets"][name]
        c = candidate_res["buckets"][name]
        print(
            f"  Bucket [{name:<9}] ({b['total_items']:>4} items) | "
            f"Baseline flagged: {b['flagged_items']:>4} ({b['hit_rate']*100:5.1f}%) | "
            f"Candidate flagged: {c['flagged_items']:>4} ({c['hit_rate']*100:5.1f}%) | "
            f"Delta: {c['flagged_items'] - b['flagged_items']:+d}"
        )
    print("=" * 88)
    print(f"[OK] Saved regression report to: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
