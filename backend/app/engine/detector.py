"""Pluggable Stage 1 ONNX Runtime weapon detector with lazy OpenVINO plugin EP support."""

from __future__ import annotations

import ast
import importlib
import importlib.util
import logging
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort

from app.engine.hashing import sha256_model

logger = logging.getLogger(__name__)

DEFAULT_CUSTOM_CLASSES: dict[int, str] = {
    0: "handgun",
    1: "long_gun",
    2: "bladed_weapon",
}
LEGACY_V1_CUSTOM_CLASSES: dict[int, str] = {0: "pistol", 1: "knife"}
DEFAULT_NMS_IOU = 0.45

OPENVINO_PROVIDER_NAME = "OpenVINOExecutionProvider"
OPENVINO_PLUGIN_MODULE = "onnxruntime_ep_openvino"

_OPENVINO_EP_LOCK = threading.Lock()
_OPENVINO_EP_REGISTERED = False
_OPENVINO_REGISTERED_NAME: str | None = None


@dataclass(frozen=True)
class Stage1Detection:
    """Single Stage 1 detection in original image pixel coordinates."""

    class_id: int
    class_name: str
    confidence: float
    bbox_x1: float
    bbox_y1: float
    bbox_x2: float
    bbox_y2: float


def parse_onnx_class_names(session: ort.InferenceSession) -> dict[int, str]:
    """Parse class index-to-name mapping from Ultralytics ONNX metadata or output tensor shape."""
    meta_map = session.get_modelmeta().custom_metadata_map or {}
    raw_names = meta_map.get("names")
    if raw_names:
        try:
            loaded = ast.literal_eval(raw_names)
            if isinstance(loaded, dict):
                return {int(k): str(v) for k, v in loaded.items()}
            if isinstance(loaded, (list, tuple)):
                return {idx: str(v) for idx, v in enumerate(loaded)}
        except (ValueError, SyntaxError):
            logger.warning("Could not parse ONNX 'names' metadata: %r", raw_names)

    out_shape = session.get_outputs()[0].shape
    numeric_dims = [d for d in out_shape[1:] if isinstance(d, int)]
    if 7 in numeric_dims:
        return dict(DEFAULT_CUSTOM_CLASSES)
    if 6 in numeric_dims:
        return dict(LEGACY_V1_CUSTOM_CLASSES)
    return {i: f"class_{i}" for i in range(80)}


def is_openvino_plugin_installed() -> bool:
    """Return True if optional `onnxruntime-ep-openvino` is importable without loading DLLs."""
    try:
        return importlib.util.find_spec(OPENVINO_PLUGIN_MODULE) is not None
    except (ImportError, ValueError):
        return False


def get_benchmarkable_providers() -> list[str]:
    """Return execution providers available for benchmarking without eager plugin loading."""
    available = set(ort.get_available_providers())
    providers: list[str] = ["CPUExecutionProvider"]

    if "CUDAExecutionProvider" in available:
        providers.append("CUDAExecutionProvider")

    if OPENVINO_PROVIDER_NAME in available or is_openvino_plugin_installed():
        providers.append(OPENVINO_PROVIDER_NAME)

    return providers


def _ensure_openvino_plugin_registered() -> str | None:
    """Lazily import and register `onnxruntime-ep-openvino` only when requested."""
    global _OPENVINO_EP_REGISTERED, _OPENVINO_REGISTERED_NAME

    if not (
        hasattr(ort, "register_execution_provider_library")
        and hasattr(ort, "get_ep_devices")
    ):
        logger.warning(
            "ONNX Runtime %s does not expose plugin EP registration APIs; "
            "cannot load %s.",
            ort.__version__,
            OPENVINO_PLUGIN_MODULE,
        )
        return None

    with _OPENVINO_EP_LOCK:
        if _OPENVINO_EP_REGISTERED and _OPENVINO_REGISTERED_NAME:
            return _OPENVINO_REGISTERED_NAME

        try:
            openvino_ep = importlib.import_module(OPENVINO_PLUGIN_MODULE)
        except ImportError:
            logger.warning(
                "Optional package '%s' is not installed; falling back from %s to CPUExecutionProvider.",
                OPENVINO_PLUGIN_MODULE,
                OPENVINO_PROVIDER_NAME,
            )
            return None

        get_lib_path = getattr(openvino_ep, "get_library_path", None)
        if not callable(get_lib_path):
            logger.warning(
                "Installed '%s' module does not provide get_library_path(); falling back to CPU.",
                OPENVINO_PLUGIN_MODULE,
            )
            return None

        try:
            lib_path = str(get_lib_path())
            get_ep_name = getattr(openvino_ep, "get_ep_name", None)
            ep_name = (
                str(get_ep_name())
                if callable(get_ep_name)
                else OPENVINO_PROVIDER_NAME
            )
            try:
                ort.register_execution_provider_library(ep_name, lib_path)
            except Exception as reg_exc:
                # Tolerate benign re-registration if another caller already loaded the plugin
                if "already registered" not in str(reg_exc).lower():
                    raise

            _OPENVINO_EP_REGISTERED = True
            _OPENVINO_REGISTERED_NAME = ep_name
            logger.info(
                "Lazily registered OpenVINO plugin EP '%s' from %s",
                ep_name,
                lib_path,
            )
            return ep_name
        except Exception as exc:
            logger.warning(
                "Failed to register OpenVINO plugin EP (%s); falling back to CPUExecutionProvider.",
                exc,
            )
            return None


def _select_openvino_ep_device(
    ep_devices: list[Any],
    ep_name: str,
    preferred_device: str | None = None,
) -> Any | None:
    """Select the preferred OrtEpDevice for OpenVINO (defaults to CPU to avoid GPU/OpenCL overhead)."""
    matching = [
        dev
        for dev in ep_devices
        if getattr(dev, "ep_name", None) == ep_name
        or "openvino" in str(getattr(dev, "ep_name", "")).lower()
    ]
    if not matching:
        return None

    target = (
        preferred_device
        or os.environ.get("FORENSIC_VISION_OPENVINO_DEVICE")
        or "CPU"
    ).strip().upper()

    for dev in matching:
        meta = getattr(dev, "ep_metadata", None) or {}
        ov_device = str(meta.get("ov_device", "")).upper()
        if ov_device == target:
            return dev

    hw_enum = getattr(ort, "OrtHardwareDeviceType", None)
    if hw_enum is not None and hasattr(hw_enum, target):
        target_hw_type = getattr(hw_enum, target)
        for dev in matching:
            inner = getattr(dev, "device", None)
            if getattr(inner, "type", None) == target_hw_type:
                return dev

    return matching[0]


def _try_create_openvino_plugin_session(
    model_path: Path,
    sess_opts: ort.SessionOptions,
    preferred_device: str | None = None,
) -> tuple[ort.InferenceSession, str, str | None] | None:
    """Create an InferenceSession bound to the lazily registered OpenVINO plugin EP."""
    if not hasattr(sess_opts, "add_provider_for_devices"):
        return None

    ep_name = _ensure_openvino_plugin_registered()
    if not ep_name:
        return None

    try:
        ep_devices = list(ort.get_ep_devices())
    except Exception as exc:
        logger.warning(
            "ort.get_ep_devices() failed after OpenVINO plugin registration (%s); falling back to CPU.",
            exc,
        )
        return None

    selected = _select_openvino_ep_device(
        ep_devices=ep_devices,
        ep_name=ep_name,
        preferred_device=preferred_device,
    )
    if selected is None:
        logger.warning(
            "No OpenVINO OrtEpDevice found for '%s'; falling back to CPUExecutionProvider.",
            ep_name,
        )
        return None

    meta = getattr(selected, "ep_metadata", None) or {}
    device_desc = str(
        meta.get("ov_device")
        or getattr(getattr(selected, "device", None), "type", "unknown")
    )

    try:
        sess_opts.add_provider_for_devices([selected], {})
        session = ort.InferenceSession(str(model_path), sess_options=sess_opts)
        active_list = session.get_providers()
        active_name = (
            OPENVINO_PROVIDER_NAME
            if any("openvino" in p.lower() for p in active_list)
            else (active_list[0] if active_list else OPENVINO_PROVIDER_NAME)
        )
        logger.info(
            "Initialized Stage 1 detector with OpenVINO plugin EP (active=%s, device=%s)",
            active_name,
            device_desc,
        )
        return session, active_name, device_desc
    except Exception as exc:
        logger.warning(
            "OpenVINO plugin EP session creation failed on device '%s' (%s); "
            "falling back to CPUExecutionProvider.",
            device_desc,
            exc,
        )
        return None


def resolve_execution_providers(requested_provider: str) -> list[str]:
    """Build ordered ONNX Runtime provider list with safe fallback to CPUExecutionProvider."""
    available = set(ort.get_available_providers())
    requested = (requested_provider or "CPUExecutionProvider").strip()

    if requested == "CPUExecutionProvider":
        return ["CPUExecutionProvider"]

    if requested in available:
        return [requested, "CPUExecutionProvider"]

    logger.warning(
        "Requested ONNX Runtime provider '%s' is not available (available=%s); "
        "falling back to CPUExecutionProvider.",
        requested,
        sorted(available),
    )
    return ["CPUExecutionProvider"]


def preprocess_letterbox(
    image_rgb: np.ndarray, target_size: int
) -> tuple[np.ndarray, float, float, float]:
    """Letterbox an RGB uint8 image into an NCHW float32 tensor in [0, 1]."""
    orig_h, orig_w = image_rgb.shape[:2]
    scale = min(target_size / orig_w, target_size / orig_h)
    new_w = int(round(orig_w * scale))
    new_h = int(round(orig_h * scale))

    resized = cv2.resize(image_rgb, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    pad_w = (target_size - new_w) / 2.0
    pad_h = (target_size - new_h) / 2.0
    top, bottom = int(round(pad_h - 0.1)), int(round(pad_h + 0.1))
    left, right = int(round(pad_w - 0.1)), int(round(pad_w + 0.1))

    padded = cv2.copyMakeBorder(
        resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114)
    )
    chw = np.transpose(padded, (2, 0, 1)).astype(np.float32) / 255.0
    return np.ascontiguousarray(chw[None, ...]), scale, float(left), float(top)


def postprocess_yolo_output(
    raw_output: np.ndarray,
    orig_w: int,
    orig_h: int,
    scale: float,
    pad_x: float,
    pad_y: float,
    conf_threshold: float,
    class_names: dict[int, str],
    iou_threshold: float = DEFAULT_NMS_IOU,
) -> list[Stage1Detection]:
    """Decode standard YOLO (1, 4+C, N) and end-to-end NMS-free (1, M, 6) ONNX outputs."""
    output = (
        np.squeeze(raw_output, axis=0)
        if raw_output.ndim == 3 and raw_output.shape[0] == 1
        else raw_output
    )
    if output.ndim != 2 or output.size == 0:
        return []

    detections: list[Stage1Detection] = []

    # Case 1: End-to-end NMS-free export (M, 6) -> [x1, y1, x2, y2, conf, cls]
    is_e2e = output.shape[1] == 6 and output.shape[0] <= 1000 and output.shape[0] != 6
    if is_e2e:
        for row in output:
            x1, y1, x2, y2, conf, cls_val = (float(v) for v in row)
            if conf < conf_threshold:
                continue
            cls_id = int(round(cls_val))
            ox1 = float(np.clip((x1 - pad_x) / scale, 0.0, orig_w - 1.0))
            oy1 = float(np.clip((y1 - pad_y) / scale, 0.0, orig_h - 1.0))
            ox2 = float(np.clip((x2 - pad_x) / scale, 0.0, orig_w - 1.0))
            oy2 = float(np.clip((y2 - pad_y) / scale, 0.0, orig_h - 1.0))
            if ox2 <= ox1 or oy2 <= oy1:
                continue
            detections.append(
                Stage1Detection(
                    class_id=cls_id,
                    class_name=class_names.get(cls_id, f"class_{cls_id}"),
                    confidence=conf,
                    bbox_x1=round(ox1, 2),
                    bbox_y1=round(oy1, 2),
                    bbox_x2=round(ox2, 2),
                    bbox_y2=round(oy2, 2),
                )
            )
        detections.sort(key=lambda d: d.confidence, reverse=True)
        return detections

    # Case 2: Standard Ultralytics YOLO export -> (4+C, N) or (N, 4+C)
    preds = output.T if output.shape[0] < output.shape[1] else output
    if preds.shape[1] < 5:
        return []

    boxes_xywh = preds[:, :4]
    class_scores = preds[:, 4:]
    cls_ids = np.argmax(class_scores, axis=1)
    confs = np.max(class_scores, axis=1)

    mask = confs >= conf_threshold
    if not np.any(mask):
        return []

    boxes_xywh = boxes_xywh[mask]
    cls_ids = cls_ids[mask]
    confs = confs[mask]

    cx, cy, bw, bh = boxes_xywh[:, 0], boxes_xywh[:, 1], boxes_xywh[:, 2], boxes_xywh[:, 3]
    x1 = np.clip((cx - bw / 2.0 - pad_x) / scale, 0.0, orig_w - 1.0)
    y1 = np.clip((cy - bh / 2.0 - pad_y) / scale, 0.0, orig_h - 1.0)
    x2 = np.clip((cx + bw / 2.0 - pad_x) / scale, 0.0, orig_w - 1.0)
    y2 = np.clip((cy + bh / 2.0 - pad_y) / scale, 0.0, orig_h - 1.0)

    for cls_id in np.unique(cls_ids):
        cls_mask = cls_ids == cls_id
        cls_x1 = x1[cls_mask]
        cls_y1 = y1[cls_mask]
        cls_x2 = x2[cls_mask]
        cls_y2 = y2[cls_mask]
        cls_confs = confs[cls_mask]

        nms_boxes = [
            [float(bx1), float(by1), float(bx2 - bx1), float(by2 - by1)]
            for bx1, by1, bx2, by2 in zip(cls_x1, cls_y1, cls_x2, cls_y2)
        ]
        keep = cv2.dnn.NMSBoxes(
            bboxes=nms_boxes,
            scores=[float(c) for c in cls_confs],
            score_threshold=float(conf_threshold),
            nms_threshold=float(iou_threshold),
        )
        if len(keep) == 0:
            continue

        cid = int(cls_id)
        for idx in np.asarray(keep).flatten():
            ox1 = float(cls_x1[idx])
            oy1 = float(cls_y1[idx])
            ox2 = float(cls_x2[idx])
            oy2 = float(cls_y2[idx])
            if ox2 <= ox1 or oy2 <= oy1:
                continue
            detections.append(
                Stage1Detection(
                    class_id=cid,
                    class_name=class_names.get(cid, f"class_{cid}"),
                    confidence=round(float(cls_confs[idx]), 6),
                    bbox_x1=round(ox1, 2),
                    bbox_y1=round(oy1, 2),
                    bbox_x2=round(ox2, 2),
                    bbox_y2=round(oy2, 2),
                )
            )

    detections.sort(key=lambda d: d.confidence, reverse=True)
    return detections


class Stage1Detector:
    """Thread-safe ONNX Runtime detector for Stage 1 weapon triage."""

    def __init__(self, model_path: Path | str, provider: str = "CPUExecutionProvider") -> None:
        self.model_path = Path(model_path).resolve()
        if not self.model_path.is_file():
            raise FileNotFoundError(f"Stage 1 ONNX model not found: {self.model_path}")

        self.model_sha256 = sha256_model(self.model_path)
        self.requested_provider = (provider or "CPUExecutionProvider").strip()
        self.active_ep_device: str | None = None

        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        session: ort.InferenceSession | None = None
        active_provider: str | None = None

        # Lazily load the standalone OpenVINO plugin EP only when explicitly requested
        if (
            self.requested_provider == OPENVINO_PROVIDER_NAME
            and OPENVINO_PROVIDER_NAME not in set(ort.get_available_providers())
        ):
            plugin_result = _try_create_openvino_plugin_session(
                model_path=self.model_path,
                sess_opts=sess_opts,
            )
            if plugin_result is not None:
                session, active_provider, self.active_ep_device = plugin_result
            else:
                # Reset clean SessionOptions before CPU fallback
                sess_opts = ort.SessionOptions()
                sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        if session is None:
            providers = resolve_execution_providers(self.requested_provider)
            try:
                session = ort.InferenceSession(
                    str(self.model_path),
                    sess_options=sess_opts,
                    providers=providers,
                )
            except Exception as exc:
                if providers != ["CPUExecutionProvider"]:
                    logger.warning(
                        "ONNX Runtime failed to initialize with providers %s (%s); "
                        "retrying with CPUExecutionProvider.",
                        providers,
                        exc,
                    )
                    fallback_opts = ort.SessionOptions()
                    fallback_opts.graph_optimization_level = (
                        ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                    )
                    session = ort.InferenceSession(
                        str(self.model_path),
                        sess_options=fallback_opts,
                        providers=["CPUExecutionProvider"],
                    )
                else:
                    raise

            active_providers = session.get_providers()
            active_provider = (
                active_providers[0] if active_providers else "CPUExecutionProvider"
            )

        self.session = session
        self.active_provider = active_provider or "CPUExecutionProvider"
        self.fallback_occurred = self.active_provider != self.requested_provider

        if self.fallback_occurred:
            logger.warning(
                "Stage 1 detector fell back from requested provider '%s' to active provider '%s'.",
                self.requested_provider,
                self.active_provider,
            )
        else:
            logger.info(
                "Stage 1 detector active with provider '%s' (model=%s)",
                self.active_provider,
                self.model_path.name,
            )

        input_meta = self.session.get_inputs()[0]
        self.input_name = input_meta.name
        input_shape = input_meta.shape
        self.imgsz = (
            int(input_shape[2])
            if len(input_shape) == 4 and isinstance(input_shape[2], int) and input_shape[2] > 0
            else 640
        )
        self.class_names = parse_onnx_class_names(self.session)

    @property
    def ordered_class_names(self) -> list[str]:
        """Return Stage 1 class names ordered by integer class ID."""
        return [self.class_names[idx] for idx in sorted(self.class_names.keys())]

    def detect(
        self,
        image_rgb: np.ndarray,
        conf_threshold: float = 0.35,
        iou_threshold: float = DEFAULT_NMS_IOU,
    ) -> tuple[list[Stage1Detection], float]:
        """Run Stage 1 inference on an RGB image and return (detections, inference_ms)."""
        orig_h, orig_w = image_rgb.shape[:2]
        t0 = time.perf_counter()
        blob, scale, pad_x, pad_y = preprocess_letterbox(image_rgb, self.imgsz)
        raw_out = self.session.run(None, {self.input_name: blob})[0]
        detections = postprocess_yolo_output(
            raw_output=raw_out,
            orig_w=orig_w,
            orig_h=orig_h,
            scale=scale,
            pad_x=pad_x,
            pad_y=pad_y,
            conf_threshold=conf_threshold,
            class_names=self.class_names,
            iou_threshold=iou_threshold,
        )
        inference_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return detections, inference_ms


_DETECTOR_CACHE: dict[tuple[str, str], Stage1Detector] = {}
_DETECTOR_LOCK = threading.Lock()


def get_stage1_detector(
    model_path: Path | str, provider: str = "CPUExecutionProvider"
) -> Stage1Detector:
    """Return a cached Stage1Detector instance for the given (model_path, provider)."""
    resolved = str(Path(model_path).resolve())
    normalized_provider = (provider or "CPUExecutionProvider").strip()
    key = (resolved, normalized_provider)
    with _DETECTOR_LOCK:
        detector = _DETECTOR_CACHE.get(key)
        if detector is None:
            detector = Stage1Detector(model_path=resolved, provider=normalized_provider)
            _DETECTOR_CACHE[key] = detector
        return detector


def get_model_class_names(
    model_path: Path | str, provider: str = "CPUExecutionProvider"
) -> list[str]:
    """Return ordered class names from the Stage 1 ONNX model without eager plugin EP loading."""
    resolved = str(Path(model_path).resolve())
    with _DETECTOR_LOCK:
        for (cached_path, _cached_provider), cached_det in _DETECTOR_CACHE.items():
            if cached_path == resolved:
                return cached_det.ordered_class_names

    try:
        # Always inspect metadata with CPUExecutionProvider unless explicitly overridden
        inspect_provider = (
            "CPUExecutionProvider"
            if (provider or "").strip() == OPENVINO_PROVIDER_NAME
            else (provider or "CPUExecutionProvider").strip()
        )
        detector = get_stage1_detector(model_path=resolved, provider=inspect_provider)
        return detector.ordered_class_names
    except Exception as exc:
        logger.warning(
            "Unable to inspect Stage 1 class names from %s (%s); using defaults.",
            resolved,
            exc,
        )
        return [DEFAULT_CUSTOM_CLASSES[idx] for idx in sorted(DEFAULT_CUSTOM_CLASSES.keys())]
