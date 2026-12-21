"""Background forensic scan pipeline with bounded producer-consumer workers, dHash clustering, archive hardening, and WS progress."""

from __future__ import annotations

import asyncio
import json
import logging
import queue as thread_queue
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.db.database import DatabaseManager
from app.db.models import AuditLog, Case, Detection, EvidenceItem, utcnow
from app.engine.classifier import NoOpStage2Classifier, Stage2Classifier
from app.engine.dedup import BurstClusterer, compute_dhash
from app.engine.detector import Stage1Detector, get_stage1_detector
from app.engine.disk_image import (
    DiskImageAdapterUnavailable,
    DiskImageFileMember,
    iter_disk_image_files,
)
from app.engine.extractors import (
    ArchiveImageMember,
    ArchiveSafetyLimits,
    ArchiveSafetySkip,
    decode_image_with_metadata,
    extract_exif_metadata,
    iter_archive_images,
    iter_video_frames,
)
from app.engine.hashing import sha256_file
from app.engine.ingest import DiscoveredFile, iter_evidence_files

logger = logging.getLogger(__name__)


@dataclass
class ScanProgress:
    """Live telemetry snapshot streamed over WebSocket."""

    case_id: int
    status: str
    total_files_scanned: int = 0
    total_flagged: int = 0
    skipped_existing: int = 0
    current_file: str | None = None
    throughput_fps: float = 0.0
    active_provider: str | None = None
    requested_provider: str | None = None
    provider_fallback: bool = False
    stage2_active: bool = False
    stage2_model_sha256: str | None = None
    error: str | None = None
    timestamp: str = field(default_factory=lambda: utcnow().isoformat())

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "status": self.status,
            "total_files_scanned": self.total_files_scanned,
            "total_flagged": self.total_flagged,
            "skipped_existing": self.skipped_existing,
            "current_file": self.current_file,
            "throughput_fps": round(self.throughput_fps, 2),
            "active_provider": self.active_provider,
            "requested_provider": self.requested_provider,
            "provider_fallback": self.provider_fallback,
            "stage2_active": self.stage2_active,
            "stage2_model_sha256": self.stage2_model_sha256,
            "error": self.error,
            "timestamp": self.timestamp,
        }


@dataclass
class _ActiveScan:
    pause_event: threading.Event
    thread: threading.Thread


@dataclass
class _PreparedWorkItem:
    """Pre-hashed and decoded artifact ready for ONNX inference and SQLite checkpointing."""

    source_path: str
    archive_member: str | None
    media_type: str
    detected_mime: str
    file_extension: str
    extension_mismatch: bool
    sha256: str
    dhash: str | None
    file_size_bytes: int
    image_width: int | None
    image_height: int | None
    has_alpha: bool
    frame_timestamp_ms: int | None
    exif_json: str | None
    image_rgb: np.ndarray | None
    skip_inference: bool
    display_label: str
    dedupe_key: tuple[str, str | None, str, int | None]


@dataclass
class _AuditNoticeItem:
    """Audit event (decode error, archive safety skip, or unavailable adapter) written by consumer."""

    event_type: str
    details: dict[str, Any]


_PreparedQueueMsg = _PreparedWorkItem | _AuditNoticeItem


def _put_with_cancel(
    target_queue: thread_queue.Queue[Any],
    item: Any,
    cancel_event: threading.Event,
    poll_interval: float = 0.05,
) -> bool:
    """Enqueue into a bounded queue while waking promptly if cancellation/pause is signaled."""
    while not cancel_event.is_set():
        try:
            target_queue.put(item, timeout=poll_interval)
            return True
        except thread_queue.Full:
            continue
    return False


def _write_audit_log(
    session: Session,
    case_id: int,
    event_type: str,
    details: dict[str, Any],
) -> None:
    session.add(
        AuditLog(
            case_id=case_id,
            event_type=event_type,
            details_json=json.dumps(details, default=str),
            created_at=utcnow(),
        )
    )


def _refresh_case_counters(session: Session, case: Case) -> tuple[int, int]:
    """Recompute exact scanned and flagged evidence item counts from SQLite."""
    scanned = int(
        session.scalar(
            select(func.count(EvidenceItem.id)).where(EvidenceItem.case_id == case.id)
        )
        or 0
    )
    flagged = int(
        session.scalar(
            select(func.count(func.distinct(Detection.evidence_item_id))).where(
                Detection.case_id == case.id
            )
        )
        or 0
    )
    case.total_files_scanned = scanned
    case.total_flagged = flagged
    return scanned, flagged


class ScanManager:
    """Coordinates read-only background forensic scans, bounded prep workers, dHash clustering, and WS progress."""

    def __init__(
        self,
        db_manager: DatabaseManager,
        default_video_sample_fps: float = 1.0,
        default_nms_iou: float = 0.45,
        stage2_classifier: Stage2Classifier | None = None,
        scan_workers: int = 3,
        scan_queue_size: int = 16,
        dedup_enabled: bool = True,
        dedup_hamming_threshold: int = 6,
        archive_limits: ArchiveSafetyLimits | None = None,
    ) -> None:
        self.db_manager = db_manager
        self.default_video_sample_fps = default_video_sample_fps
        self.default_nms_iou = default_nms_iou
        self.stage2_classifier: Stage2Classifier = stage2_classifier or NoOpStage2Classifier()
        self.scan_workers = max(1, int(scan_workers))
        self.scan_queue_size = max(2, int(scan_queue_size))
        self.dedup_enabled = bool(dedup_enabled)
        self.dedup_hamming_threshold = max(0, int(dedup_hamming_threshold))
        self.archive_limits = archive_limits or ArchiveSafetyLimits()

        self._lock = threading.Lock()
        self._active_scans: dict[int, _ActiveScan] = {}
        self._progress: dict[int, ScanProgress] = {}
        self._subscribers: dict[int, set[tuple[asyncio.AbstractEventLoop, asyncio.Queue[dict[str, Any]]]]] = {}

    # ------------------------------------------------------------------
    # Progress subscription helpers (WebSocket bridge)
    # ------------------------------------------------------------------

    def subscribe(
        self,
        case_id: int,
        loop: asyncio.AbstractEventLoop,
    ) -> asyncio.Queue[dict[str, Any]]:
        """Register an asyncio queue to receive thread-safe progress updates for case_id."""
        queue_out: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=128)
        with self._lock:
            self._subscribers.setdefault(case_id, set()).add((loop, queue_out))
        return queue_out

    def unsubscribe(
        self,
        case_id: int,
        loop: asyncio.AbstractEventLoop,
        queue: asyncio.Queue[dict[str, Any]],
    ) -> None:
        """Unregister a WebSocket subscriber queue."""
        with self._lock:
            subs = self._subscribers.get(case_id)
            if subs:
                subs.discard((loop, queue))
                if not subs:
                    self._subscribers.pop(case_id, None)

    def clear_case_state(self, case_id: int) -> None:
        """Drop cached in-memory progress snapshot after a case is deleted."""
        with self._lock:
            self._progress.pop(case_id, None)
            self._active_scans.pop(case_id, None)

    def get_progress(self, case_id: int) -> dict[str, Any]:
        """Return latest in-memory progress snapshot or synthesize one from SQLite."""
        with self._lock:
            snap = self._progress.get(case_id)
            if snap is not None:
                return snap.to_dict()

        with self.db_manager.session_scope() as session:
            case = session.get(Case, case_id)
            if case is None:
                return ScanProgress(case_id=case_id, status="not_found").to_dict()
            return ScanProgress(
                case_id=case.id,
                status=case.status,
                total_files_scanned=case.total_files_scanned,
                total_flagged=case.total_flagged,
                active_provider=case.provider,
                requested_provider=case.provider,
                provider_fallback=False,
                stage2_active=bool(case.stage2_active or self.stage2_classifier.is_active),
                stage2_model_sha256=case.stage2_model_sha256 or self.stage2_classifier.model_sha256,
            ).to_dict()

    def _broadcast(self, progress: ScanProgress) -> None:
        payload = progress.to_dict()
        with self._lock:
            self._progress[progress.case_id] = progress
            subscribers = list(self._subscribers.get(progress.case_id, ()))

        for loop, q_sub in subscribers:
            if loop.is_closed():
                continue

            def _enqueue(
                q: asyncio.Queue[dict[str, Any]] = q_sub,
                msg: dict[str, Any] = payload,
            ) -> None:
                if q.full():
                    try:
                        q.get_nowait()
                    except asyncio.QueueEmpty:
                        pass
                try:
                    q.put_nowait(msg)
                except asyncio.QueueFull:
                    pass

            try:
                loop.call_soon_threadsafe(_enqueue)
            except RuntimeError:
                pass

    # ------------------------------------------------------------------
    # Lifecycle control API
    # ------------------------------------------------------------------

    def is_running(self, case_id: int) -> bool:
        with self._lock:
            active = self._active_scans.get(case_id)
            return active is not None and active.thread.is_alive()

    def start_scan(
        self,
        case_id: int,
        video_sample_fps: float | None = None,
        is_resume: bool = False,
    ) -> Case:
        """Start or resume a background forensic scan for `case_id`."""
        fps = video_sample_fps if video_sample_fps is not None else self.default_video_sample_fps

        with self._lock:
            active = self._active_scans.get(case_id)
            if active is not None and active.thread.is_alive():
                raise RuntimeError(f"Case {case_id} already has an active running scan.")

            with self.db_manager.session_scope() as session:
                case = session.get(Case, case_id)
                if case is None:
                    raise KeyError(f"Case {case_id} not found.")

                case.status = "running"
                case.completed_at = None
                case.stage2_active = self.stage2_classifier.is_active
                case.stage2_model_sha256 = self.stage2_classifier.model_sha256
                start_details: dict[str, Any] = {
                    "target_path": case.target_path,
                    "model_path": case.model_path,
                    "model_sha256": case.model_sha256,
                    "stage2_active": self.stage2_classifier.is_active,
                    "stage2_classifier": self.stage2_classifier.name,
                    "stage2_model_sha256": self.stage2_classifier.model_sha256,
                    "confidence_threshold": case.confidence_threshold,
                    "provider": case.provider,
                    "video_sample_fps": fps,
                    "scan_workers": self.scan_workers,
                    "scan_queue_size": self.scan_queue_size,
                    "dedup_enabled": self.dedup_enabled,
                    "dedup_hamming_threshold": self.dedup_hamming_threshold,
                }
                if self.stage2_classifier.model_path is not None:
                    start_details["stage2_model_path"] = str(self.stage2_classifier.model_path)
                _write_audit_log(
                    session,
                    case_id=case.id,
                    event_type="scan_resumed" if is_resume else "scan_started",
                    details=start_details,
                )
                session.commit()
                session.refresh(case)
                initial_scanned = case.total_files_scanned
                initial_flagged = case.total_flagged
                requested_provider = case.provider

            pause_event = threading.Event()
            worker = threading.Thread(
                target=self._run_worker,
                args=(case_id, fps, pause_event, is_resume),
                name=f"forensic-scan-case-{case_id}",
                daemon=True,
            )
            self._active_scans[case_id] = _ActiveScan(pause_event=pause_event, thread=worker)
            self._progress[case_id] = ScanProgress(
                case_id=case_id,
                status="running",
                total_files_scanned=initial_scanned,
                total_flagged=initial_flagged,
                current_file=None,
                throughput_fps=0.0,
                active_provider=requested_provider,
                requested_provider=requested_provider,
                provider_fallback=False,
                stage2_active=self.stage2_classifier.is_active,
                stage2_model_sha256=self.stage2_classifier.model_sha256,
            )
            worker.start()

        self._broadcast(self._progress[case_id])
        return case

    def pause_scan(self, case_id: int, wait_timeout: float = 5.0) -> Case:
        """Request a clean checkpoint pause for an active scan."""
        with self._lock:
            active = self._active_scans.get(case_id)
            if active is None or not active.thread.is_alive():
                raise RuntimeError(f"Case {case_id} does not have an active running scan.")
            active.pause_event.set()
            thread = active.thread

        thread.join(timeout=wait_timeout)

        with self.db_manager.session_scope() as session:
            case = session.get(Case, case_id)
            if case is None:
                raise KeyError(f"Case {case_id} not found.")
            return case

    def shutdown(self, timeout: float = 5.0) -> None:
        """Signal all running scans to pause cleanly on application shutdown."""
        with self._lock:
            active_items = list(self._active_scans.values())
            for item in active_items:
                item.pause_event.set()
        for item in active_items:
            if item.thread.is_alive():
                item.thread.join(timeout=timeout)

    # ------------------------------------------------------------------
    # Worker implementation (bounded producer-consumer)
    # ------------------------------------------------------------------

    def _load_existing_checkpoints(
        self, session: Session, case_id: int
    ) -> tuple[
        set[tuple[str, str | None, str]],
        set[tuple[str, str, int]],
        list[tuple[str, str]],
    ]:
        """Load already-scanned item keys and existing clusters from SQLite for idempotent resume."""
        rows = session.execute(
            select(
                EvidenceItem.source_path,
                EvidenceItem.archive_member,
                EvidenceItem.sha256,
                EvidenceItem.media_type,
                EvidenceItem.frame_timestamp_ms,
                EvidenceItem.cluster_id,
                EvidenceItem.dhash,
            )
            .where(EvidenceItem.case_id == case_id)
            .order_by(EvidenceItem.id.asc())
        ).all()

        item_keys: set[tuple[str, str | None, str]] = set()
        video_frame_keys: set[tuple[str, str, int]] = set()
        existing_clusters: list[tuple[str, str]] = []
        for source_path, archive_member, digest, media_type, frame_ts, cid, dhash_val in rows:
            item_keys.add((source_path, archive_member, digest))
            if media_type == "video_frame" and frame_ts is not None:
                video_frame_keys.add((source_path, digest, int(frame_ts)))
            if cid and dhash_val:
                existing_clusters.append((cid, dhash_val))
        return item_keys, video_frame_keys, existing_clusters

    def _run_worker(
        self,
        case_id: int,
        video_sample_fps: float,
        pause_event: threading.Event,
        is_resume: bool,
    ) -> None:
        started_wall = time.perf_counter()
        newly_processed = 0
        skipped_lock = threading.Lock()
        skipped_counter = [0]

        def _increment_skipped() -> None:
            with skipped_lock:
                skipped_counter[0] += 1

        def _get_skipped() -> int:
            with skipped_lock:
                return skipped_counter[0]

        requested_provider = "CPUExecutionProvider"
        active_provider = "CPUExecutionProvider"
        provider_fallback = False

        try:
            with self.db_manager.session_scope() as session:
                case = session.get(Case, case_id)
                if case is None:
                    return
                target_path = Path(case.target_path)
                model_path = Path(case.model_path)
                requested_provider = case.provider
                conf_threshold = float(case.confidence_threshold)
                min_scan_dim = int(case.min_scan_dimension or 0)
                existing_keys, existing_video_frames, existing_clusters = (
                    self._load_existing_checkpoints(session, case_id)
                )
                total_scanned, total_flagged = _refresh_case_counters(session, case)

            clusterer = (
                BurstClusterer(
                    hamming_threshold=self.dedup_hamming_threshold,
                    existing_clusters=existing_clusters,
                )
                if self.dedup_enabled
                else None
            )

            detector = get_stage1_detector(model_path=model_path, provider=requested_provider)
            active_provider = detector.active_provider
            provider_fallback = active_provider != requested_provider

            if provider_fallback:
                with self.db_manager.session_scope() as session:
                    case = session.get(Case, case_id)
                    if case is not None:
                        case.provider = active_provider
                        _write_audit_log(
                            session,
                            case_id=case_id,
                            event_type="provider_fallback",
                            details={
                                "requested_provider": requested_provider,
                                "active_provider": active_provider,
                            },
                        )
                        session.commit()

                self._broadcast(
                    ScanProgress(
                        case_id=case_id,
                        status="running",
                        total_files_scanned=total_scanned,
                        total_flagged=total_flagged,
                        skipped_existing=0,
                        current_file=None,
                        throughput_fps=0.0,
                        active_provider=active_provider,
                        requested_provider=requested_provider,
                        provider_fallback=True,
                        stage2_active=self.stage2_classifier.is_active,
                        stage2_model_sha256=self.stage2_classifier.model_sha256,
                    )
                )

            file_queue: thread_queue.Queue[DiscoveredFile] = thread_queue.Queue(
                maxsize=max(self.scan_queue_size * 2, self.scan_workers * 4)
            )
            prepared_queue: thread_queue.Queue[_PreparedQueueMsg] = thread_queue.Queue(
                maxsize=self.scan_queue_size
            )

            cancel_event = threading.Event()
            walker_done = threading.Event()
            all_prep_done = threading.Event()
            fatal_error_lock = threading.Lock()
            fatal_error: list[BaseException] = []
            remaining_prep_lock = threading.Lock()
            remaining_prep = [self.scan_workers]

            def _record_fatal(exc: BaseException) -> None:
                with fatal_error_lock:
                    if not fatal_error:
                        fatal_error.append(exc)
                cancel_event.set()

            def _walker_thread() -> None:
                try:
                    for discovered in iter_evidence_files(target_path):
                        if pause_event.is_set() or cancel_event.is_set():
                            break
                        if not _put_with_cancel(file_queue, discovered, cancel_event):
                            break
                except BaseException as exc:
                    _record_fatal(exc)
                finally:
                    walker_done.set()

            def _prepare_archive_member(
                source_str: str,
                container_sha: str,
                member: ArchiveImageMember,
            ) -> bool:
                member_key = (source_str, member.member_path, container_sha)
                if member_key in existing_keys:
                    _increment_skipped()
                    return True

                try:
                    exif_meta = extract_exif_metadata(member.raw_bytes)
                    exif_meta["archive_member_sha256"] = member.member_sha256
                    exif_meta["container_kind"] = member.container_kind
                    exif_meta["container_extension"] = member.container_extension
                    exif_meta["container_extension_mismatch"] = (
                        member.container_extension_mismatch
                    )
                    if member.path_traversal_sanitized and member.raw_member_path:
                        exif_meta["raw_archive_member"] = member.raw_member_path
                        exif_meta["path_traversal_sanitized"] = True
                    decoded = decode_image_with_metadata(member.raw_bytes)
                    item_dhash = compute_dhash(decoded.image_rgb)
                except (OSError, ValueError) as exc:
                    logger.warning(
                        "Skipping undecodable archive image %s::%s: %s",
                        source_str,
                        member.member_path,
                        exc,
                    )
                    _put_with_cancel(
                        prepared_queue,
                        _AuditNoticeItem(
                            event_type="item_decode_error",
                            details={
                                "source_path": source_str,
                                "archive_member": member.member_path,
                                "error": str(exc),
                            },
                        ),
                        cancel_event,
                    )
                    return True

                below_min_dim = (
                    min_scan_dim > 0 and min(decoded.width, decoded.height) < min_scan_dim
                )
                if below_min_dim:
                    exif_meta["inference_skipped_reason"] = (
                        f"below_min_scan_dimension ({min_scan_dim}px)"
                    )

                prepared = _PreparedWorkItem(
                    source_path=source_str,
                    archive_member=member.member_path,
                    media_type="archive_image",
                    detected_mime=member.detected_mime,
                    file_extension=member.file_extension,
                    extension_mismatch=member.extension_mismatch,
                    sha256=container_sha,
                    dhash=item_dhash,
                    file_size_bytes=member.member_size_bytes,
                    image_width=decoded.width,
                    image_height=decoded.height,
                    has_alpha=decoded.has_alpha,
                    frame_timestamp_ms=None,
                    exif_json=json.dumps(exif_meta),
                    image_rgb=None if below_min_dim else decoded.image_rgb,
                    skip_inference=below_min_dim,
                    display_label=f"{source_str}::{member.member_path}",
                    dedupe_key=(source_str, member.member_path, container_sha, None),
                )
                return _put_with_cancel(prepared_queue, prepared, cancel_event)

            def _prep_worker_thread() -> None:
                try:
                    while not (pause_event.is_set() or cancel_event.is_set()):
                        try:
                            discovered = file_queue.get(timeout=0.05)
                        except thread_queue.Empty:
                            if walker_done.is_set():
                                break
                            continue

                        source_str = str(discovered.path)
                        try:
                            file_sha = sha256_file(discovered.path)
                        except OSError as exc:
                            logger.warning(
                                "Skipping unreadable evidence file %s: %s", source_str, exc
                            )
                            continue

                        if discovered.category == "image":
                            key = (source_str, None, file_sha)
                            if key in existing_keys:
                                _increment_skipped()
                                continue

                            try:
                                raw_bytes = discovered.path.read_bytes()
                                exif_meta = extract_exif_metadata(raw_bytes)
                                decoded = decode_image_with_metadata(raw_bytes)
                                item_dhash = compute_dhash(decoded.image_rgb)
                            except (OSError, ValueError) as exc:
                                logger.warning(
                                    "Skipping undecodable image %s: %s", source_str, exc
                                )
                                _put_with_cancel(
                                    prepared_queue,
                                    _AuditNoticeItem(
                                        event_type="item_decode_error",
                                        details={"source_path": source_str, "error": str(exc)},
                                    ),
                                    cancel_event,
                                )
                                continue

                            below_min_dim = (
                                min_scan_dim > 0
                                and min(decoded.width, decoded.height) < min_scan_dim
                            )
                            if below_min_dim:
                                exif_meta["inference_skipped_reason"] = (
                                    f"below_min_scan_dimension ({min_scan_dim}px)"
                                )

                            prepared = _PreparedWorkItem(
                                source_path=source_str,
                                archive_member=None,
                                media_type="image",
                                detected_mime=discovered.detected_mime,
                                file_extension=discovered.file_extension,
                                extension_mismatch=discovered.extension_mismatch,
                                sha256=file_sha,
                                dhash=item_dhash,
                                file_size_bytes=discovered.file_size_bytes,
                                image_width=decoded.width,
                                image_height=decoded.height,
                                has_alpha=decoded.has_alpha,
                                frame_timestamp_ms=None,
                                exif_json=json.dumps(exif_meta) if exif_meta else None,
                                image_rgb=None if below_min_dim else decoded.image_rgb,
                                skip_inference=below_min_dim,
                                display_label=source_str,
                                dedupe_key=(source_str, None, file_sha, None),
                            )
                            if not _put_with_cancel(prepared_queue, prepared, cancel_event):
                                break

                        elif discovered.category == "archive":
                            for entry in iter_archive_images(
                                discovered.path,
                                detected_mime=discovered.detected_mime,
                                container_extension_mismatch=discovered.extension_mismatch,
                                limits=self.archive_limits,
                            ):
                                if pause_event.is_set() or cancel_event.is_set():
                                    break
                                if isinstance(entry, ArchiveSafetySkip):
                                    _put_with_cancel(
                                        prepared_queue,
                                        _AuditNoticeItem(
                                            event_type="archive_safety_skip",
                                            details={
                                                "container_path": entry.container_path,
                                                "member_name": entry.member_name,
                                                "reason": entry.reason,
                                                **entry.details,
                                            },
                                        ),
                                        cancel_event,
                                    )
                                    continue
                                if not _prepare_archive_member(source_str, file_sha, entry):
                                    break

                        elif discovered.category == "disk_image":
                            for entry in iter_disk_image_files(
                                discovered.path, limits=self.archive_limits
                            ):
                                if pause_event.is_set() or cancel_event.is_set():
                                    break
                                if isinstance(entry, DiskImageAdapterUnavailable):
                                    _put_with_cancel(
                                        prepared_queue,
                                        _AuditNoticeItem(
                                            event_type="disk_image_adapter_unavailable",
                                            details={
                                                "source_path": entry.source_path,
                                                "reason": entry.reason,
                                            },
                                        ),
                                        cancel_event,
                                    )
                                    continue
                                if isinstance(entry, ArchiveSafetySkip):
                                    _put_with_cancel(
                                        prepared_queue,
                                        _AuditNoticeItem(
                                            event_type="archive_safety_skip",
                                            details={
                                                "container_path": entry.container_path,
                                                "member_name": entry.member_name,
                                                "reason": entry.reason,
                                                **entry.details,
                                            },
                                        ),
                                        cancel_event,
                                    )
                                    continue
                                if isinstance(entry, ArchiveImageMember):
                                    if not _prepare_archive_member(source_str, file_sha, entry):
                                        break
                                    continue
                                if isinstance(entry, DiskImageFileMember):
                                    disk_key = (source_str, entry.internal_path, file_sha)
                                    if disk_key in existing_keys:
                                        _increment_skipped()
                                        continue
                                    try:
                                        exif_meta = extract_exif_metadata(entry.raw_bytes)
                                        exif_meta["disk_member_sha256"] = entry.member_sha256
                                        exif_meta["partition_index"] = entry.partition_index
                                        exif_meta["partition_offset_bytes"] = (
                                            entry.partition_offset_bytes
                                        )
                                        decoded = decode_image_with_metadata(entry.raw_bytes)
                                        item_dhash = compute_dhash(decoded.image_rgb)
                                    except (OSError, ValueError) as exc:
                                        _put_with_cancel(
                                            prepared_queue,
                                            _AuditNoticeItem(
                                                event_type="item_decode_error",
                                                details={
                                                    "source_path": source_str,
                                                    "archive_member": entry.internal_path,
                                                    "error": str(exc),
                                                },
                                            ),
                                            cancel_event,
                                        )
                                        continue

                                    below_min_dim = (
                                        min_scan_dim > 0
                                        and min(decoded.width, decoded.height) < min_scan_dim
                                    )
                                    if below_min_dim:
                                        exif_meta["inference_skipped_reason"] = (
                                            f"below_min_scan_dimension ({min_scan_dim}px)"
                                        )
                                    prepared = _PreparedWorkItem(
                                        source_path=source_str,
                                        archive_member=entry.internal_path,
                                        media_type="disk_image_file",
                                        detected_mime=entry.detected_mime,
                                        file_extension=entry.file_extension,
                                        extension_mismatch=entry.extension_mismatch,
                                        sha256=file_sha,
                                        dhash=item_dhash,
                                        file_size_bytes=entry.file_size_bytes,
                                        image_width=decoded.width,
                                        image_height=decoded.height,
                                        has_alpha=decoded.has_alpha,
                                        frame_timestamp_ms=None,
                                        exif_json=json.dumps(exif_meta),
                                        image_rgb=None if below_min_dim else decoded.image_rgb,
                                        skip_inference=below_min_dim,
                                        display_label=f"{source_str}::{entry.internal_path}",
                                        dedupe_key=(source_str, entry.internal_path, file_sha, None),
                                    )
                                    if not _put_with_cancel(prepared_queue, prepared, cancel_event):
                                        break

                        elif discovered.category == "video":
                            for sample in iter_video_frames(
                                discovered.path, sample_fps=video_sample_fps
                            ):
                                if pause_event.is_set() or cancel_event.is_set():
                                    break

                                frame_key = (source_str, file_sha, sample.frame_timestamp_ms)
                                if frame_key in existing_video_frames:
                                    _increment_skipped()
                                    continue

                                frame_h, frame_w = sample.image_rgb.shape[:2]
                                item_dhash = compute_dhash(sample.image_rgb)
                                frame_meta: dict[str, Any] = {
                                    "frame_index": sample.frame_index,
                                    "frame_timestamp_ms": sample.frame_timestamp_ms,
                                }
                                below_min_dim = (
                                    min_scan_dim > 0
                                    and min(int(frame_w), int(frame_h)) < min_scan_dim
                                )
                                if below_min_dim:
                                    frame_meta["inference_skipped_reason"] = (
                                        f"below_min_scan_dimension ({min_scan_dim}px)"
                                    )

                                prepared = _PreparedWorkItem(
                                    source_path=source_str,
                                    archive_member=None,
                                    media_type="video_frame",
                                    detected_mime=discovered.detected_mime,
                                    file_extension=discovered.file_extension,
                                    extension_mismatch=discovered.extension_mismatch,
                                    sha256=file_sha,
                                    dhash=item_dhash,
                                    file_size_bytes=discovered.file_size_bytes,
                                    image_width=int(frame_w),
                                    image_height=int(frame_h),
                                    has_alpha=False,
                                    frame_timestamp_ms=sample.frame_timestamp_ms,
                                    exif_json=json.dumps(frame_meta),
                                    image_rgb=None if below_min_dim else sample.image_rgb,
                                    skip_inference=below_min_dim,
                                    display_label=f"{source_str}@{sample.frame_timestamp_ms}ms",
                                    dedupe_key=(
                                        source_str,
                                        None,
                                        file_sha,
                                        sample.frame_timestamp_ms,
                                    ),
                                )
                                if not _put_with_cancel(prepared_queue, prepared, cancel_event):
                                    break
                except BaseException as exc:
                    _record_fatal(exc)
                finally:
                    with remaining_prep_lock:
                        remaining_prep[0] -= 1
                        if remaining_prep[0] <= 0:
                            all_prep_done.set()

            walker = threading.Thread(
                target=_walker_thread,
                name=f"forensic-walker-case-{case_id}",
                daemon=True,
            )
            prep_threads = [
                threading.Thread(
                    target=_prep_worker_thread,
                    name=f"forensic-prep-{idx + 1}-case-{case_id}",
                    daemon=True,
                )
                for idx in range(self.scan_workers)
            ]

            walker.start()
            for t in prep_threads:
                t.start()

            paused = False
            seen_in_run: set[tuple[str, str | None, str, int | None]] = set()

            try:
                while True:
                    if pause_event.is_set():
                        paused = True
                        cancel_event.set()
                        break

                    if fatal_error:
                        cancel_event.set()
                        break

                    try:
                        msg = prepared_queue.get(timeout=0.05)
                    except thread_queue.Empty:
                        if all_prep_done.is_set():
                            break
                        continue

                    if pause_event.is_set():
                        paused = True
                        cancel_event.set()
                        break

                    if isinstance(msg, _AuditNoticeItem):
                        with self.db_manager.session_scope() as session:
                            _write_audit_log(
                                session,
                                case_id=case_id,
                                event_type=msg.event_type,
                                details=msg.details,
                            )
                            session.commit()
                        continue

                    if msg.dedupe_key in seen_in_run:
                        _increment_skipped()
                        continue
                    seen_in_run.add(msg.dedupe_key)

                    assigned_cluster_id = (
                        clusterer.assign(msg.dhash)
                        if (clusterer is not None and msg.dhash is not None)
                        else None
                    )

                    evidence_item = EvidenceItem(
                        case_id=case_id,
                        source_path=msg.source_path,
                        archive_member=msg.archive_member,
                        media_type=msg.media_type,
                        detected_mime=msg.detected_mime,
                        file_extension=msg.file_extension,
                        extension_mismatch=msg.extension_mismatch,
                        sha256=msg.sha256,
                        dhash=msg.dhash,
                        cluster_id=assigned_cluster_id,
                        file_size_bytes=msg.file_size_bytes,
                        image_width=msg.image_width,
                        image_height=msg.image_height,
                        has_alpha=msg.has_alpha,
                        frame_timestamp_ms=msg.frame_timestamp_ms,
                        exif_json=msg.exif_json,
                        scanned_at=utcnow(),
                    )
                    total_scanned, total_flagged = self._persist_item_and_detections(
                        case_id=case_id,
                        evidence_item=evidence_item,
                        image_rgb=msg.image_rgb,
                        detector=detector,
                        conf_threshold=conf_threshold,
                        skip_inference=msg.skip_inference,
                    )

                    newly_processed += 1
                    elapsed = max(time.perf_counter() - started_wall, 1e-6)
                    self._broadcast(
                        ScanProgress(
                            case_id=case_id,
                            status="running",
                            total_files_scanned=total_scanned,
                            total_flagged=total_flagged,
                            skipped_existing=_get_skipped(),
                            current_file=msg.display_label,
                            throughput_fps=newly_processed / elapsed,
                            active_provider=active_provider,
                            requested_provider=requested_provider,
                            provider_fallback=provider_fallback,
                            stage2_active=self.stage2_classifier.is_active,
                            stage2_model_sha256=self.stage2_classifier.model_sha256,
                        )
                    )
            finally:
                cancel_event.set()
                walker.join(timeout=3.0)
                for t in prep_threads:
                    t.join(timeout=3.0)
                while not prepared_queue.empty():
                    try:
                        prepared_queue.get_nowait()
                    except thread_queue.Empty:
                        break

            if fatal_error:
                raise fatal_error[0]

            elapsed = max(time.perf_counter() - started_wall, 1e-6)
            skipped_total = _get_skipped()
            final_status = "paused" if paused else "completed"
            with self.db_manager.session_scope() as session:
                case = session.get(Case, case_id)
                if case is not None:
                    total_scanned, total_flagged = _refresh_case_counters(session, case)
                    case.status = final_status
                    if final_status == "completed":
                        case.completed_at = utcnow()
                    _write_audit_log(
                        session,
                        case_id=case_id,
                        event_type="scan_paused" if paused else "scan_completed",
                        details={
                            "is_resume": is_resume,
                            "newly_processed": newly_processed,
                            "skipped_existing": skipped_total,
                            "total_files_scanned": total_scanned,
                            "total_flagged": total_flagged,
                            "active_provider": active_provider,
                            "stage2_active": self.stage2_classifier.is_active,
                            "stage2_model_sha256": self.stage2_classifier.model_sha256,
                            "scan_workers": self.scan_workers,
                            "elapsed_sec": round(elapsed, 3),
                        },
                    )
                    session.commit()

            self._broadcast(
                ScanProgress(
                    case_id=case_id,
                    status=final_status,
                    total_files_scanned=total_scanned,
                    total_flagged=total_flagged,
                    skipped_existing=skipped_total,
                    current_file=None,
                    throughput_fps=newly_processed / elapsed if newly_processed > 0 else 0.0,
                    active_provider=active_provider,
                    requested_provider=requested_provider,
                    provider_fallback=provider_fallback,
                    stage2_active=self.stage2_classifier.is_active,
                    stage2_model_sha256=self.stage2_classifier.model_sha256,
                )
            )

        except Exception as exc:
            logger.exception("Forensic scan failed for case %s: %s", case_id, exc)
            with self.db_manager.session_scope() as session:
                case = session.get(Case, case_id)
                if case is not None:
                    total_scanned, total_flagged = _refresh_case_counters(session, case)
                    case.status = "failed"
                    _write_audit_log(
                        session,
                        case_id=case_id,
                        event_type="scan_failed",
                        details={"error": str(exc)},
                    )
                    session.commit()
                else:
                    total_scanned, total_flagged = 0, 0

            self._broadcast(
                ScanProgress(
                    case_id=case_id,
                    status="failed",
                    total_files_scanned=total_scanned,
                    total_flagged=total_flagged,
                    skipped_existing=_get_skipped(),
                    current_file=None,
                    throughput_fps=0.0,
                    active_provider=active_provider,
                    requested_provider=requested_provider,
                    provider_fallback=provider_fallback,
                    stage2_active=self.stage2_classifier.is_active,
                    stage2_model_sha256=self.stage2_classifier.model_sha256,
                    error=str(exc),
                )
            )
        finally:
            with self._lock:
                current = self._active_scans.get(case_id)
                if current is not None and current.thread is threading.current_thread():
                    self._active_scans.pop(case_id, None)

    def _persist_item_and_detections(
        self,
        case_id: int,
        evidence_item: EvidenceItem,
        image_rgb: Any,
        detector: Stage1Detector,
        conf_threshold: float,
        skip_inference: bool = False,
    ) -> tuple[int, int]:
        """Run Stage 1 + Stage 2 inference on one decoded RGB image and checkpoint to SQLite."""
        if skip_inference or image_rgb is None:
            detections = []
            inference_ms = 0.0
        else:
            detections, inference_ms = detector.detect(
                image_rgb=image_rgb,
                conf_threshold=conf_threshold,
                iou_threshold=self.default_nms_iou,
            )

        with self.db_manager.session_scope() as session:
            session.add(evidence_item)
            session.flush()

            for det in detections:
                stage2_res = self.stage2_classifier.classify(
                    image_rgb=image_rgb,
                    bbox_xyxy=(det.bbox_x1, det.bbox_y1, det.bbox_x2, det.bbox_y2),
                    stage1_class=det.class_name,
                )
                session.add(
                    Detection(
                        evidence_item_id=evidence_item.id,
                        case_id=case_id,
                        stage1_class=det.class_name,
                        stage1_conf=det.confidence,
                        bbox_x1=det.bbox_x1,
                        bbox_y1=det.bbox_y1,
                        bbox_x2=det.bbox_x2,
                        bbox_y2=det.bbox_y2,
                        stage2_subtype=stage2_res.subtype if stage2_res else None,
                        stage2_conf=stage2_res.confidence if stage2_res else None,
                        inference_ms=inference_ms,
                        review_status="pending",
                        analyst_notes=None,
                        reviewed_at=None,
                    )
                )

            case = session.get(Case, case_id)
            assert case is not None
            total_scanned, total_flagged = _refresh_case_counters(session, case)
            session.commit()
            return total_scanned, total_flagged
