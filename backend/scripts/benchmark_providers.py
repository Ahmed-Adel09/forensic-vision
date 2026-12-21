#!/usr/bin/env python3
r"""Benchmark Stage 1 ONNX weapon detection across available ONNX Runtime execution providers.

Measures steady-state latency (mean / median / P95 ms/img), throughput (img/min),
session initialization overhead, detection parity, and peak RSS memory delta (MB)
over `backend/tests/fixtures/demo_images/` with zero extra pip dependencies.

Usage (Windows PowerShell):
    cd backend
    .\.venv\Scripts\python.exe scripts\benchmark_providers.py
"""

from __future__ import annotations

import argparse
import ctypes
import gc
import json
import os
import platform
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Ensure `backend/` is importable regardless of current working directory
SCRIPTS_DIR = Path(__file__).resolve().parent
BACKEND_DIR = SCRIPTS_DIR.parent
REPO_ROOT = BACKEND_DIR.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import numpy as np
import onnxruntime as ort

from app.engine.detector import (
    Stage1Detector,
    get_benchmarkable_providers,
    is_openvino_plugin_installed,
)
from app.engine.extractors import decode_image_rgb
from app.engine.hashing import sha256_model


def _read_process_memory_mb() -> tuple[float, float]:
    """Return (current_rss_mb, peak_rss_mb) using OS-native stdlib calls (no psutil required)."""
    if sys.platform == "win32":
        from ctypes import wintypes

        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE

        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        psapi.GetProcessMemoryInfo.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
            wintypes.DWORD,
        ]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL

        counters = PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
        handle = kernel32.GetCurrentProcess()
        if psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
            return (
                counters.WorkingSetSize / (1024.0 * 1024.0),
                counters.PeakWorkingSetSize / (1024.0 * 1024.0),
            )
        return 0.0, 0.0

    import resource

    usage = resource.getrusage(resource.RUSAGE_SELF)
    # Linux reports KiB; macOS reports bytes
    divisor = (1024.0 * 1024.0) if sys.platform == "darwin" else 1024.0
    rss_mb = usage.ru_maxrss / divisor
    return rss_mb, rss_mb


def _percentile(sorted_values: list[float], pct: float) -> float:
    """Compute linear-interpolated percentile on a pre-sorted non-empty list."""
    if len(sorted_values) == 1:
        return sorted_values[0]
    rank = (pct / 100.0) * (len(sorted_values) - 1)
    lo = int(rank)
    hi = min(lo + 1, len(sorted_values) - 1)
    frac = rank - lo
    return sorted_values[lo] + frac * (sorted_values[hi] - sorted_values[lo])


def _load_demo_images(images_dir: Path) -> list[tuple[str, np.ndarray]]:
    """Pre-decode all fixture images into memory so benchmark isolates inference latency."""
    image_paths = sorted(
        p
        for p in images_dir.iterdir()
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    )
    if not image_paths:
        raise FileNotFoundError(f"No benchmark images found in {images_dir}")

    decoded: list[tuple[str, np.ndarray]] = []
    for path in image_paths:
        decoded.append((path.name, decode_image_rgb(path.read_bytes())))
    return decoded


def benchmark_single_provider(
    model_path: Path,
    images: list[tuple[str, np.ndarray]],
    provider: str,
    passes: int,
    warmup_passes: int,
    conf_threshold: float,
) -> dict[str, Any]:
    """Run warmup + steady-state inference benchmark for one ONNX Runtime provider."""
    gc.collect()
    baseline_rss_mb, _ = _read_process_memory_mb()
    observed_peak_rss_mb = baseline_rss_mb

    t_init0 = time.perf_counter()
    detector = Stage1Detector(model_path=model_path, provider=provider)
    session_init_ms = (time.perf_counter() - t_init0) * 1000.0

    cur_rss, _ = _read_process_memory_mb()
    observed_peak_rss_mb = max(observed_peak_rss_mb, cur_rss)

    # Warmup passes (stabilize JIT/graph compilation and thread pools)
    warmup_count = 0
    for _ in range(warmup_passes):
        for _, img_rgb in images:
            detector.detect(img_rgb, conf_threshold=conf_threshold)
            warmup_count += 1
        cur_rss, _ = _read_process_memory_mb()
        observed_peak_rss_mb = max(observed_peak_rss_mb, cur_rss)

    # Timed steady-state passes
    latencies_ms: list[float] = []
    detections_per_pass: list[int] = []
    t_wall0 = time.perf_counter()
    for _ in range(passes):
        pass_dets = 0
        for _, img_rgb in images:
            dets, infer_ms = detector.detect(img_rgb, conf_threshold=conf_threshold)
            latencies_ms.append(infer_ms)
            pass_dets += len(dets)
        detections_per_pass.append(pass_dets)
        cur_rss, _ = _read_process_memory_mb()
        observed_peak_rss_mb = max(observed_peak_rss_mb, cur_rss)
    wall_sec = max(time.perf_counter() - t_wall0, 1e-6)

    rss_after_mb, process_peak_mb = _read_process_memory_mb()
    observed_peak_rss_mb = max(observed_peak_rss_mb, rss_after_mb)
    peak_rss_delta_mb = max(0.0, observed_peak_rss_mb - baseline_rss_mb)

    sorted_lat = sorted(latencies_ms)
    mean_ms = statistics.fmean(sorted_lat)
    median_ms = statistics.median(sorted_lat)
    p95_ms = _percentile(sorted_lat, 95.0)
    throughput_img_per_min = (len(latencies_ms) / wall_sec) * 60.0

    result = {
        "requested_provider": provider,
        "active_provider": detector.active_provider,
        "active_ep_device": detector.active_ep_device,
        "fallback_occurred": detector.fallback_occurred,
        "session_init_ms": round(session_init_ms, 2),
        "num_images": len(images),
        "warmup_inferences": warmup_count,
        "passes": passes,
        "total_inferences": len(latencies_ms),
        "mean_ms": round(mean_ms, 3),
        "median_ms": round(median_ms, 3),
        "p95_ms": round(p95_ms, 3),
        "min_ms": round(sorted_lat[0], 3),
        "max_ms": round(sorted_lat[-1], 3),
        "throughput_img_per_min": round(throughput_img_per_min, 1),
        "wall_sec": round(wall_sec, 3),
        "detections_per_pass": detections_per_pass[0] if detections_per_pass else 0,
        "baseline_rss_mb": round(baseline_rss_mb, 2),
        "peak_rss_mb": round(observed_peak_rss_mb, 2),
        "process_peak_rss_mb": round(process_peak_mb, 2),
        "peak_rss_delta_mb": round(peak_rss_delta_mb, 2),
    }

    # Release session before measuring next provider
    del detector
    gc.collect()
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark Stage 1 ONNX inference across available ONNX Runtime providers."
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=REPO_ROOT / "models" / "stage1" / "best.onnx",
        help="Path to Stage 1 ONNX model (default: models/stage1/best.onnx).",
    )
    parser.add_argument(
        "--images-dir",
        type=Path,
        default=BACKEND_DIR / "tests" / "fixtures" / "demo_images",
        help="Directory of benchmark images (default: backend/tests/fixtures/demo_images).",
    )
    parser.add_argument(
        "--passes",
        type=int,
        default=5,
        help="Number of timed full passes over the image set (default: 5).",
    )
    parser.add_argument(
        "--warmup-passes",
        type=int,
        default=1,
        help="Number of untimed warmup passes per provider (default: 1).",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.35,
        help="Confidence threshold for detection parity check (default: 0.35).",
    )
    parser.add_argument(
        "--providers",
        nargs="+",
        default=None,
        help="Explicit provider names to benchmark (default: auto-detect available providers).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "cases" / "benchmark_providers.json",
        help="Destination JSON file (default: cases/benchmark_providers.json).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    model_path = args.model.resolve()
    images_dir = args.images_dir.resolve()
    output_path = args.output.resolve()

    if not model_path.is_file():
        print(f"[ERROR] Model not found: {model_path}", file=sys.stderr)
        return 1
    if not images_dir.is_dir():
        print(f"[ERROR] Images directory not found: {images_dir}", file=sys.stderr)
        return 1

    images = _load_demo_images(images_dir)
    providers = args.providers if args.providers else get_benchmarkable_providers()

    print("=" * 92)
    print("  Forensic Vision AI — Stage 1 ONNX Execution Provider Benchmark")
    print("=" * 92)
    print(f"  Model           : {model_path}")
    print(f"  Model SHA-256   : {sha256_model(model_path)[:16]}...")
    print(f"  Images          : {len(images)} images from {images_dir}")
    print(f"  Timed Passes    : {args.passes} ({len(images) * args.passes} inferences/provider, {args.warmup_passes} warmup)")
    print(f"  ONNX Runtime    : {ort.__version__} (built-in={ort.get_available_providers()})")
    print(f"  OpenVINO Plugin : {'installed' if is_openvino_plugin_installed() else 'not installed (optional)'}")
    print(f"  Providers Tested: {providers}")
    print("-" * 92)

    results: list[dict[str, Any]] = []
    for prov in providers:
        res = benchmark_single_provider(
            model_path=model_path,
            images=images,
            provider=prov,
            passes=max(1, args.passes),
            warmup_passes=max(0, args.warmup_passes),
            conf_threshold=args.conf,
        )
        results.append(res)

    header = (
        f"{'Requested Provider':<28} {'Active Provider':<24} "
        f"{'Mean(ms)':>9} {'Med(ms)':>9} {'P95(ms)':>9} {'Img/min':>9} {'RSS+MB':>8} {'Dets':>5}"
    )
    print(header)
    print("-" * len(header))
    for r in results:
        print(
            f"{r['requested_provider']:<28} {r['active_provider']:<24} "
            f"{r['mean_ms']:>9.2f} {r['median_ms']:>9.2f} {r['p95_ms']:>9.2f} "
            f"{r['throughput_img_per_min']:>9.1f} {r['peak_rss_delta_mb']:>8.2f} "
            f"{r['detections_per_pass']:>5d}"
        )
    print("=" * 92)

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "environment": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "cpu_count": os.cpu_count(),
            "python_version": platform.python_version(),
            "onnxruntime_version": ort.__version__,
            "available_builtin_providers": ort.get_available_providers(),
            "openvino_plugin_installed": is_openvino_plugin_installed(),
        },
        "benchmark_config": {
            "model_path": str(model_path),
            "model_sha256": sha256_model(model_path),
            "images_dir": str(images_dir),
            "num_images": len(images),
            "warmup_passes": max(0, args.warmup_passes),
            "passes": max(1, args.passes),
            "conf_threshold": args.conf,
        },
        "results": results,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[OK] Saved benchmark report to: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
