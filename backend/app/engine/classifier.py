"""Pluggable Stage 2 fine-grained weapon sub-type classifier (ONNX + NoOp fallback)."""

from __future__ import annotations

import json
import logging
import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort

from app.engine.detector import resolve_execution_providers
from app.engine.hashing import sha256_model

logger = logging.getLogger(__name__)

DEFAULT_STAGE2_CROP_PADDING = 0.10


@dataclass(frozen=True)
class Stage2Result:
    """Fine-grained weapon sub-type classification returned by a Stage 2 classifier."""

    subtype: str
    confidence: float
    is_rejected: bool = False


@dataclass(frozen=True)
class Stage2LabelsManifest:
    """Parsed `models/stage2/labels.json` contract for ONNX Stage 2 classification."""

    classes: tuple[str, ...]
    input_size: int | None
    mean: tuple[float, float, float]
    std: tuple[float, float, float]
    confidence_threshold: float
    reject_classes: frozenset[str]


def crop_detection_rgb(
    image_rgb: np.ndarray,
    bbox_xyxy: tuple[float, float, float, float],
    padding: float = DEFAULT_STAGE2_CROP_PADDING,
) -> np.ndarray | None:
    """Crop a Stage 1 detection from an RGB image with symmetric padding clamped to bounds."""
    if image_rgb.ndim < 2 or image_rgb.shape[0] <= 0 or image_rgb.shape[1] <= 0:
        return None

    img_h, img_w = int(image_rgb.shape[0]), int(image_rgb.shape[1])
    x1, y1, x2, y2 = (float(v) for v in bbox_xyxy)
    if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
        return None

    # Normalize potentially swapped coordinates
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1

    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    pad_frac = max(0.0, float(padding))
    pad_x = bw * pad_frac
    pad_y = bh * pad_frac

    cx1 = max(0, min(img_w - 1, int(math.floor(x1 - pad_x))))
    cy1 = max(0, min(img_h - 1, int(math.floor(y1 - pad_y))))
    cx2 = max(cx1 + 1, min(img_w, int(math.ceil(x2 + pad_x))))
    cy2 = max(cy1 + 1, min(img_h, int(math.ceil(y2 + pad_y))))

    crop = image_rgb[cy1:cy2, cx1:cx2]
    if crop.size == 0:
        return None
    return np.ascontiguousarray(crop)


def load_stage2_labels_manifest(labels_path: Path | str) -> Stage2LabelsManifest:
    """Parse and validate `labels.json` for Stage 2 ONNX inference."""
    path = Path(labels_path).resolve()
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Stage 2 labels manifest must be a JSON object: {path}")

    raw_classes = raw.get("classes")
    classes_list: list[str]
    if isinstance(raw_classes, list) and raw_classes:
        classes_list = [str(c).strip() for c in raw_classes]
    elif isinstance(raw_classes, dict) and raw_classes:
        ordered = sorted(((int(k), str(v).strip()) for k, v in raw_classes.items()), key=lambda t: t[0])
        classes_list = [name for _, name in ordered]
    else:
        raise ValueError(f"Stage 2 labels manifest missing non-empty 'classes': {path}")

    raw_size = raw.get("input_size")
    input_size = int(raw_size) if raw_size is not None else None
    if input_size is not None and input_size <= 0:
        raise ValueError(f"Invalid Stage 2 input_size: {input_size}")

    raw_mean = raw.get("mean", [0.0, 0.0, 0.0])
    raw_std = raw.get("std", [1.0, 1.0, 1.0])
    if not (isinstance(raw_mean, list) and len(raw_mean) == 3):
        raise ValueError(f"Stage 2 manifest 'mean' must be a 3-element list: {path}")
    if not (isinstance(raw_std, list) and len(raw_std) == 3):
        raise ValueError(f"Stage 2 manifest 'std' must be a 3-element list: {path}")

    mean = (float(raw_mean[0]), float(raw_mean[1]), float(raw_mean[2]))
    std = (float(raw_std[0]), float(raw_std[1]), float(raw_std[2]))
    if any(s <= 0.0 for s in std):
        raise ValueError(f"Stage 2 manifest 'std' values must be > 0: {path}")

    conf_threshold = float(raw.get("confidence_threshold", 0.0))
    raw_reject = raw.get("reject_classes", [])
    reject_classes = (
        frozenset(str(c).strip() for c in raw_reject if str(c).strip())
        if isinstance(raw_reject, list)
        else frozenset()
    )

    return Stage2LabelsManifest(
        classes=tuple(classes_list),
        input_size=input_size,
        mean=mean,
        std=std,
        confidence_threshold=conf_threshold,
        reject_classes=reject_classes,
    )


def _scores_to_probabilities(raw_scores: np.ndarray) -> np.ndarray:
    """Convert raw logits or probabilities to normalized float64 probabilities."""
    vec = np.asarray(raw_scores, dtype=np.float64).reshape(-1)
    if vec.size == 0:
        return vec
    # Already a valid probability distribution (e.g. Ultralytics classification ONNX export)
    total = float(np.sum(vec))
    if np.min(vec) >= -1e-4 and np.max(vec) <= 1.0 + 1e-4 and abs(total - 1.0) <= 1e-2:
        clipped = np.clip(vec, 0.0, 1.0)
        norm = float(np.sum(clipped))
        return clipped / norm if norm > 0.0 else clipped

    shifted = vec - float(np.max(vec))
    exps = np.exp(shifted)
    denom = float(np.sum(exps))
    return exps / denom if denom > 0.0 else np.zeros_like(vec)


class Stage2Classifier(ABC):
    """Abstract interface for optional Stage 2 sub-type classification (e.g., firearm/blade model)."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable identifier of the classifier implementation."""

    @property
    def is_active(self) -> bool:
        """Return True when real Stage 2 weights are loaded and active."""
        return False

    @property
    def model_path(self) -> Path | None:
        return None

    @property
    def model_sha256(self) -> str | None:
        return None

    @property
    def active_provider(self) -> str | None:
        return None

    @property
    def class_names(self) -> tuple[str, ...]:
        return ()

    @property
    def reject_classes(self) -> frozenset[str]:
        return frozenset()

    @abstractmethod
    def classify(
        self,
        image_rgb: np.ndarray,
        bbox_xyxy: tuple[float, float, float, float],
        stage1_class: str,
    ) -> Stage2Result | None:
        """Classify a Stage 1 cropped detection region, or return None if abstaining/disabled."""


class NoOpStage2Classifier(Stage2Classifier):
    """Default fallback stub that leaves Stage 2 fields null when Stage 2 weights are absent."""

    @property
    def name(self) -> str:
        return "noop-stage2-stub"

    def classify(
        self,
        image_rgb: np.ndarray,
        bbox_xyxy: tuple[float, float, float, float],
        stage1_class: str,
    ) -> Stage2Result | None:
        return None


class OnnxStage2Classifier(Stage2Classifier):
    """ONNX Runtime Stage 2 fine-grained sub-type classifier operating on Stage 1 crops."""

    def __init__(
        self,
        model_path: Path | str,
        labels_path: Path | str,
        crop_padding: float = DEFAULT_STAGE2_CROP_PADDING,
        provider: str = "CPUExecutionProvider",
    ) -> None:
        self._model_path = Path(model_path).resolve()
        self._labels_path = Path(labels_path).resolve()
        if not self._model_path.is_file():
            raise FileNotFoundError(f"Stage 2 ONNX model not found: {self._model_path}")
        if not self._labels_path.is_file():
            raise FileNotFoundError(f"Stage 2 labels manifest not found: {self._labels_path}")

        self.manifest = load_stage2_labels_manifest(self._labels_path)
        self.crop_padding = max(0.0, float(crop_padding))
        self._model_sha256 = sha256_model(self._model_path)

        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        providers = resolve_execution_providers(provider)
        try:
            self.session = ort.InferenceSession(
                str(self._model_path),
                sess_options=sess_opts,
                providers=providers,
            )
        except Exception as exc:
            if providers != ["CPUExecutionProvider"]:
                logger.warning(
                    "Stage 2 ONNX session failed with %s (%s); falling back to CPUExecutionProvider.",
                    providers,
                    exc,
                )
                self.session = ort.InferenceSession(
                    str(self._model_path),
                    sess_options=sess_opts,
                    providers=["CPUExecutionProvider"],
                )
            else:
                raise

        active_providers = self.session.get_providers()
        self._active_provider = (
            active_providers[0] if active_providers else "CPUExecutionProvider"
        )

        input_meta = self.session.get_inputs()[0]
        self.input_name = input_meta.name
        input_shape = input_meta.shape
        inferred_size = (
            int(input_shape[2])
            if len(input_shape) == 4 and isinstance(input_shape[2], int) and input_shape[2] > 0
            else 224
        )
        self.input_size = self.manifest.input_size or inferred_size
        self._mean_arr = np.asarray(self.manifest.mean, dtype=np.float32).reshape(1, 3, 1, 1)
        self._std_arr = np.asarray(self.manifest.std, dtype=np.float32).reshape(1, 3, 1, 1)

        logger.info(
            "Stage 2 ONNX classifier ACTIVE: model=%s (sha256=%s...), provider=%s, classes=%d, input=%dx%d, pad=%.2f",
            self._model_path.name,
            self._model_sha256[:12],
            self._active_provider,
            len(self.manifest.classes),
            self.input_size,
            self.input_size,
            self.crop_padding,
        )

    @property
    def name(self) -> str:
        return f"onnx-stage2:{self._model_path.name}"

    @property
    def is_active(self) -> bool:
        return True

    @property
    def model_path(self) -> Path:
        return self._model_path

    @property
    def model_sha256(self) -> str:
        return self._model_sha256

    @property
    def active_provider(self) -> str:
        return self._active_provider

    @property
    def class_names(self) -> tuple[str, ...]:
        return self.manifest.classes

    @property
    def reject_classes(self) -> frozenset[str]:
        return self.manifest.reject_classes

    def preprocess_crop(self, crop_rgb: np.ndarray) -> np.ndarray:
        """Resize RGB crop to model input size, scale to [0, 1], normalize, and format as NCHW."""
        resized = cv2.resize(
            crop_rgb,
            (self.input_size, self.input_size),
            interpolation=cv2.INTER_LINEAR,
        )
        chw = np.transpose(resized, (2, 0, 1)).astype(np.float32) / 255.0
        blob = chw[None, ...]
        blob = (blob - self._mean_arr) / self._std_arr
        return np.ascontiguousarray(blob, dtype=np.float32)

    def classify(
        self,
        image_rgb: np.ndarray,
        bbox_xyxy: tuple[float, float, float, float],
        stage1_class: str,
    ) -> Stage2Result | None:
        """Crop a Stage 1 detection and classify its fine-grained sub-type."""
        crop_rgb = crop_detection_rgb(
            image_rgb=image_rgb,
            bbox_xyxy=bbox_xyxy,
            padding=self.crop_padding,
        )
        if crop_rgb is None:
            return None

        blob = self.preprocess_crop(crop_rgb)
        raw_out = self.session.run(None, {self.input_name: blob})[0]
        probs = _scores_to_probabilities(raw_out)
        if probs.size == 0:
            return None

        top_idx = int(np.argmax(probs))
        top_conf = float(probs[top_idx])
        if top_conf < self.manifest.confidence_threshold:
            return None

        label = (
            self.manifest.classes[top_idx]
            if top_idx < len(self.manifest.classes)
            else f"subtype_{top_idx}"
        )
        return Stage2Result(
            subtype=label,
            confidence=round(top_conf, 6),
            is_rejected=label in self.manifest.reject_classes,
        )


def load_stage2_classifier(
    enabled: bool,
    model_path: Path | str,
    labels_path: Path | str,
    crop_padding: float = DEFAULT_STAGE2_CROP_PADDING,
    provider: str = "CPUExecutionProvider",
) -> Stage2Classifier:
    """Load OnnxStage2Classifier if enabled and artifacts exist; otherwise fall back cleanly."""
    if not enabled:
        logger.info("Stage 2 classifier inactive (STAGE2_ENABLED=false); using NoOpStage2Classifier.")
        return NoOpStage2Classifier()

    resolved_model = Path(model_path).expanduser().resolve()
    resolved_labels = Path(labels_path).expanduser().resolve()

    if not resolved_model.is_file() or not resolved_labels.is_file():
        missing = [
            str(p)
            for p in (resolved_model, resolved_labels)
            if not p.is_file()
        ]
        logger.info(
            "Stage 2 classifier inactive (missing artifact(s): %s); "
            "continuing with Stage 1 only (NoOpStage2Classifier).",
            ", ".join(missing),
        )
        return NoOpStage2Classifier()

    try:
        return OnnxStage2Classifier(
            model_path=resolved_model,
            labels_path=resolved_labels,
            crop_padding=crop_padding,
            provider=provider,
        )
    except Exception as exc:
        logger.warning(
            "Failed to initialize Stage 2 ONNX classifier (%s); "
            "falling back cleanly to NoOpStage2Classifier.",
            exc,
        )
        return NoOpStage2Classifier()
