"""Read-only media extractors: EXIF metadata, alpha-safe decode, hardened ZIP/OOXML/TAR/7z readers, and video sampler."""

from __future__ import annotations

import io
import logging
import math
import posixpath
import re
import tarfile
import zipfile
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import exifread
import numpy as np
from PIL import Image, ImageOps

from app.engine.hashing import sha256_bytes
from app.engine.ingest import (
    SUPPORTED_ARCHIVE_MIMES,
    SUPPORTED_IMAGE_MIMES,
    inspect_magic_bytes,
    is_extension_mismatch,
    is_office_zip_extension,
)

logger = logging.getLogger(__name__)
logging.getLogger("exifread").setLevel(logging.ERROR)

ALPHA_COMPOSITE_BG_RGB: tuple[int, int, int] = (128, 128, 128)
ALPHA_PIL_MODES: frozenset[str] = frozenset({"RGBA", "LA", "PA", "RGBa", "La"})

_TAR_MIMES: frozenset[str] = frozenset(
    {"application/x-tar", "application/gzip", "application/x-bzip2", "application/x-xz"}
)
_ZIP_MIMES: frozenset[str] = frozenset(
    {
        "application/zip",
        "application/vnd.openxmlformats-officedocument.presentationml.presentation",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        "application/vnd.oasis.opendocument.text",
        "application/vnd.oasis.opendocument.spreadsheet",
        "application/vnd.oasis.opendocument.presentation",
        "application/epub+zip",
    }
)
_7Z_MIMES: frozenset[str] = frozenset({"application/x-7z-compressed"})
_WINDOWS_DRIVE_RE = re.compile(r"^[a-zA-Z]:")


@dataclass(frozen=True)
class ArchiveSafetyLimits:
    """Hard resource and zip-bomb safety limits enforced during in-memory archive reading."""

    max_member_bytes: int = 50 * 1024 * 1024
    max_total_bytes: int = 500 * 1024 * 1024
    max_compression_ratio: float = 100.0
    max_members: int = 5000
    max_depth: int = 2


@dataclass
class _ArchiveBudgetState:
    """Mutable per-container accounting across top-level and nested archives."""

    total_bytes_read: int = 0
    total_members_seen: int = 0


@dataclass(frozen=True)
class ArchiveSafetySkip:
    """Auditable notification emitted whenever an archive member is rejected by safety limits."""

    container_path: str
    member_name: str
    reason: str
    details: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class DecodedImage:
    """Decoded EXIF-oriented RGB image along with original pixel dimensions and alpha provenance."""

    image_rgb: np.ndarray
    width: int
    height: int
    source_mode: str
    has_alpha: bool


@dataclass(frozen=True)
class ArchiveImageMember:
    """In-memory image member read from ZIP, OOXML, TAR.*, or 7z with zero disk extraction."""

    member_path: str
    raw_bytes: bytes
    detected_mime: str
    file_extension: str
    extension_mismatch: bool
    container_extension_mismatch: bool
    container_extension: str
    container_kind: str
    member_size_bytes: int
    member_sha256: str
    raw_member_path: str | None = None
    path_traversal_sanitized: bool = False


@dataclass(frozen=True)
class VideoFrameSample:
    """Sampled RGB video frame along with its deterministic timestamp in milliseconds."""

    frame_index: int
    frame_timestamp_ms: int
    image_rgb: np.ndarray


def sanitize_archive_member_path(raw_path: str) -> tuple[str, bool]:
    """Sanitize an archive member path to strip path-traversal segments without touching disk."""
    normalized = raw_path.replace("\\", "/")
    had_traversal = False

    if normalized.startswith("/") or _WINDOWS_DRIVE_RE.match(normalized):
        had_traversal = True
        normalized = _WINDOWS_DRIVE_RE.sub("", normalized).lstrip("/")

    safe_parts: list[str] = []
    for seg in normalized.split("/"):
        if not seg or seg == ".":
            continue
        if seg == "..":
            had_traversal = True
            continue
        safe_parts.append(seg)

    sanitized = posixpath.join(*safe_parts) if safe_parts else "unnamed_member"
    return sanitized, had_traversal


def decode_image_with_metadata(
    raw_bytes: bytes,
    alpha_bg_rgb: tuple[int, int, int] = ALPHA_COMPOSITE_BG_RGB,
) -> DecodedImage:
    """Decode raw image bytes to an EXIF-oriented RGB uint8 array, compositing alpha safely."""
    with Image.open(io.BytesIO(raw_bytes)) as pil_img:
        source_mode = pil_img.mode
        has_alpha = source_mode in ALPHA_PIL_MODES or ("transparency" in pil_img.info)
        oriented = ImageOps.exif_transpose(pil_img)

        if has_alpha:
            rgba = oriented.convert("RGBA")
            background = Image.new("RGBA", rgba.size, (*alpha_bg_rgb, 255))
            rgb_img = Image.alpha_composite(background, rgba).convert("RGB")
        else:
            rgb_img = oriented.convert("RGB")

        arr = np.asarray(rgb_img, dtype=np.uint8)
        height, width = arr.shape[:2]
        return DecodedImage(
            image_rgb=arr,
            width=int(width),
            height=int(height),
            source_mode=source_mode,
            has_alpha=has_alpha,
        )


def decode_image_rgb(
    raw_bytes: bytes,
    alpha_bg_rgb: tuple[int, int, int] = ALPHA_COMPOSITE_BG_RGB,
) -> np.ndarray:
    """Decode raw image bytes to an EXIF-oriented RGB uint8 numpy array in memory."""
    return decode_image_with_metadata(raw_bytes, alpha_bg_rgb=alpha_bg_rgb).image_rgb


def _ratio_to_float(ratio: Any) -> float | None:
    try:
        num = float(ratio.num)
        den = float(ratio.den)
        if den == 0.0:
            return None
        return num / den
    except (AttributeError, TypeError, ValueError):
        return None


def _dms_to_decimal(dms_tag: Any, ref_tag: Any) -> float | None:
    values = getattr(dms_tag, "values", None)
    if not values or len(values) < 3:
        return None

    deg = _ratio_to_float(values[0])
    minutes = _ratio_to_float(values[1])
    seconds = _ratio_to_float(values[2])
    if deg is None or minutes is None or seconds is None:
        return None

    decimal = deg + (minutes / 60.0) + (seconds / 3600.0)
    ref = str(ref_tag).strip().upper() if ref_tag is not None else ""
    if ref in {"S", "W"}:
        decimal = -abs(decimal)
    return round(decimal, 7)


def extract_exif_metadata(raw_bytes: bytes) -> dict[str, Any]:
    """Extract camera, capture datetime, and GPS coordinates from image bytes via ExifRead."""
    try:
        tags = exifread.process_file(io.BytesIO(raw_bytes), details=False, strict=False)
    except Exception as exc:
        logger.debug("EXIF extraction skipped/failed: %s", exc)
        return {}

    if not tags:
        return {}

    metadata: dict[str, Any] = {}
    tag_mapping = {
        "camera_make": ("Image Make",),
        "camera_model": ("Image Model",),
        "datetime_original": ("EXIF DateTimeOriginal", "EXIF DateTimeDigitized", "Image DateTime"),
        "software": ("Image Software",),
        "orientation": ("Image Orientation",),
    }

    for key, candidate_tags in tag_mapping.items():
        for tag_name in candidate_tags:
            if tag_name in tags:
                val = str(tags[tag_name]).strip()
                if val:
                    metadata[key] = val
                    break

    lat = _dms_to_decimal(tags.get("GPS GPSLatitude"), tags.get("GPS GPSLatitudeRef"))
    lon = _dms_to_decimal(tags.get("GPS GPSLongitude"), tags.get("GPS GPSLongitudeRef"))
    if lat is not None and lon is not None:
        gps_info: dict[str, Any] = {"latitude": lat, "longitude": lon}
        alt_tag = tags.get("GPS GPSAltitude")
        if alt_tag is not None and getattr(alt_tag, "values", None):
            alt_val = _ratio_to_float(alt_tag.values[0])
            if alt_val is not None:
                alt_ref = str(tags.get("GPS GPSAltitudeRef", "0")).strip()
                if alt_ref == "1":
                    alt_val = -abs(alt_val)
                gps_info["altitude_m"] = round(alt_val, 2)
        metadata["gps"] = gps_info

    return metadata


def _read_stream_bounded(
    stream: Any,
    max_member_bytes: int,
    remaining_total_bytes: int,
    compressed_size_hint: int | None = None,
    max_compression_ratio: float | None = None,
    chunk_size: int = 65536,
) -> tuple[bytes | None, str | None, dict[str, Any]]:
    """Stream-read an archive member enforcing byte and compression-ratio limits before OOM."""
    buf = bytearray()
    while True:
        chunk = stream.read(chunk_size)
        if not chunk:
            break
        buf.extend(chunk)
        read_len = len(buf)

        if read_len > max_member_bytes:
            return (
                None,
                "max_member_bytes_exceeded",
                {"bytes_read": read_len, "max_member_bytes": max_member_bytes},
            )
        if read_len > remaining_total_bytes:
            return (
                None,
                "max_total_bytes_exceeded",
                {"bytes_read": read_len, "remaining_total_bytes": remaining_total_bytes},
            )
        if (
            compressed_size_hint is not None
            and max_compression_ratio is not None
            and read_len >= 4096
        ):
            ratio = read_len / max(compressed_size_hint, 1)
            if ratio > max_compression_ratio:
                return (
                    None,
                    "compression_ratio_exceeded",
                    {
                        "observed_ratio": round(ratio, 2),
                        "max_compression_ratio": max_compression_ratio,
                        "compressed_bytes": compressed_size_hint,
                        "decompressed_bytes": read_len,
                    },
                )
    return bytes(buf), None, {}


def _detect_container_kind(detected_mime: str, container_ext: str) -> str:
    if detected_mime in _ZIP_MIMES:
        return "office" if is_office_zip_extension(container_ext) else "zip"
    if detected_mime in _TAR_MIMES:
        return "tar"
    if detected_mime in _7Z_MIMES:
        return "7z"
    return "archive"


def _dispatch_extracted_member(
    *,
    container_path_str: str,
    container_ext: str,
    container_kind: str,
    container_extension_mismatch: bool,
    raw_member_name: str,
    member_prefix: str,
    raw_bytes: bytes,
    limits: ArchiveSafetyLimits,
    budget: _ArchiveBudgetState,
    depth: int,
) -> Iterator[ArchiveImageMember | ArchiveSafetySkip]:
    """Classify one already-read in-memory archive member as an image or nested archive."""
    sanitized_name, had_traversal = sanitize_archive_member_path(raw_member_name)
    display_path = f"{member_prefix}::{sanitized_name}" if member_prefix else sanitized_name
    raw_compound = f"{member_prefix}::{raw_member_name}" if member_prefix else raw_member_name

    guessed = inspect_magic_bytes(raw_bytes)
    if guessed is None:
        return

    detected_mime, guessed_ext = guessed
    if detected_mime in SUPPORTED_IMAGE_MIMES:
        member_ext = Path(sanitized_name).suffix.lower()
        member_mismatch = is_extension_mismatch(
            file_extension=member_ext,
            detected_mime=detected_mime,
            fallback_extension=guessed_ext,
        )
        yield ArchiveImageMember(
            member_path=display_path,
            raw_bytes=raw_bytes,
            detected_mime=detected_mime,
            file_extension=member_ext,
            extension_mismatch=member_mismatch,
            container_extension_mismatch=container_extension_mismatch,
            container_extension=container_ext,
            container_kind=container_kind,
            member_size_bytes=len(raw_bytes),
            member_sha256=sha256_bytes(raw_bytes),
            raw_member_path=raw_compound if had_traversal else None,
            path_traversal_sanitized=had_traversal,
        )
        return

    if detected_mime in SUPPORTED_ARCHIVE_MIMES:
        if depth >= limits.max_depth:
            yield ArchiveSafetySkip(
                container_path=container_path_str,
                member_name=display_path,
                reason="max_depth_exceeded",
                details={"depth": depth + 1, "max_depth": limits.max_depth},
            )
            return

        yield from _iter_archive_bytes(
            container_path_str=container_path_str,
            source_obj=io.BytesIO(raw_bytes),
            source_compressed_size=len(raw_bytes),
            detected_mime=detected_mime,
            container_ext=container_ext,
            container_kind=container_kind,
            container_extension_mismatch=container_extension_mismatch,
            limits=limits,
            budget=budget,
            depth=depth + 1,
            member_prefix=display_path,
        )


def _iter_zip_stream(
    *,
    container_path_str: str,
    source_obj: Path | io.BytesIO,
    container_ext: str,
    container_kind: str,
    container_extension_mismatch: bool,
    limits: ArchiveSafetyLimits,
    budget: _ArchiveBudgetState,
    depth: int,
    member_prefix: str,
) -> Iterator[ArchiveImageMember | ArchiveSafetySkip]:
    try:
        with zipfile.ZipFile(source_obj, mode="r") as zf:
            members = sorted(zf.infolist(), key=lambda info: info.filename)
            for info in members:
                if info.is_dir():
                    continue
                if info.filename.startswith("__MACOSX/") or "/__MACOSX/" in info.filename:
                    continue

                sanitized_name, _ = sanitize_archive_member_path(info.filename)
                display_name = (
                    f"{member_prefix}::{sanitized_name}" if member_prefix else sanitized_name
                )

                budget.total_members_seen += 1
                if budget.total_members_seen > limits.max_members:
                    yield ArchiveSafetySkip(
                        container_path=container_path_str,
                        member_name=display_name,
                        reason="max_members_exceeded",
                        details={
                            "members_seen": budget.total_members_seen,
                            "max_members": limits.max_members,
                        },
                    )
                    return

                if info.file_size <= 0:
                    continue

                # Pre-decompression safety checks from ZIP central directory headers
                # Check zip-bomb compression ratio FIRST so hostile bombs are labeled accurately
                if info.file_size >= 4096:
                    ratio = info.file_size / max(info.compress_size, 1)
                    if ratio > limits.max_compression_ratio:
                        yield ArchiveSafetySkip(
                            container_path=container_path_str,
                            member_name=display_name,
                            reason="compression_ratio_exceeded",
                            details={
                                "declared_ratio": round(ratio, 2),
                                "max_compression_ratio": limits.max_compression_ratio,
                                "compressed_bytes": info.compress_size,
                                "uncompressed_bytes": info.file_size,
                            },
                        )
                        continue

                if info.file_size > limits.max_member_bytes:
                    yield ArchiveSafetySkip(
                        container_path=container_path_str,
                        member_name=display_name,
                        reason="max_member_bytes_exceeded",
                        details={
                            "declared_size": info.file_size,
                            "max_member_bytes": limits.max_member_bytes,
                        },
                    )
                    continue

                remaining_total = limits.max_total_bytes - budget.total_bytes_read
                if remaining_total <= 0 or info.file_size > remaining_total:
                    yield ArchiveSafetySkip(
                        container_path=container_path_str,
                        member_name=display_name,
                        reason="max_total_bytes_exceeded",
                        details={
                            "total_bytes_read": budget.total_bytes_read,
                            "member_bytes": info.file_size,
                            "max_total_bytes": limits.max_total_bytes,
                        },
                    )
                    continue

                try:
                    with zf.open(info, mode="r") as member_stream:
                        raw_bytes, skip_reason, skip_details = _read_stream_bounded(
                            stream=member_stream,
                            max_member_bytes=limits.max_member_bytes,
                            remaining_total_bytes=remaining_total,
                            compressed_size_hint=max(info.compress_size, 1),
                            max_compression_ratio=limits.max_compression_ratio,
                        )
                except (RuntimeError, zipfile.BadZipFile, OSError) as exc:
                    logger.warning(
                        "Skipping unreadable ZIP member %s::%s: %s",
                        container_path_str,
                        info.filename,
                        exc,
                    )
                    continue

                if skip_reason is not None or raw_bytes is None:
                    yield ArchiveSafetySkip(
                        container_path=container_path_str,
                        member_name=display_name,
                        reason=skip_reason or "max_member_bytes_exceeded",
                        details=skip_details,
                    )
                    continue

                budget.total_bytes_read += len(raw_bytes)
                yield from _dispatch_extracted_member(
                    container_path_str=container_path_str,
                    container_ext=container_ext,
                    container_kind=container_kind,
                    container_extension_mismatch=container_extension_mismatch,
                    raw_member_name=info.filename,
                    member_prefix=member_prefix,
                    raw_bytes=raw_bytes,
                    limits=limits,
                    budget=budget,
                    depth=depth,
                )
    except (zipfile.BadZipFile, OSError) as exc:
        logger.warning("Skipping corrupt or unreadable ZIP archive %s: %s", container_path_str, exc)


def _iter_tar_stream(
    *,
    container_path_str: str,
    source_obj: Path | io.BytesIO,
    source_compressed_size: int,
    detected_mime: str,
    container_ext: str,
    container_kind: str,
    container_extension_mismatch: bool,
    limits: ArchiveSafetyLimits,
    budget: _ArchiveBudgetState,
    depth: int,
    member_prefix: str,
) -> Iterator[ArchiveImageMember | ArchiveSafetySkip]:
    is_compressed = detected_mime != "application/x-tar"
    try:
        open_kwargs: dict[str, Any] = {"mode": "r:*"}
        if isinstance(source_obj, Path):
            open_kwargs["name"] = source_obj
        else:
            source_obj.seek(0)
            open_kwargs["fileobj"] = source_obj

        with tarfile.open(**open_kwargs) as tf:
            decompressed_in_tar = 0
            for member in tf:
                if not member.isfile():
                    continue

                sanitized_name, _ = sanitize_archive_member_path(member.name)
                display_name = (
                    f"{member_prefix}::{sanitized_name}" if member_prefix else sanitized_name
                )

                budget.total_members_seen += 1
                if budget.total_members_seen > limits.max_members:
                    yield ArchiveSafetySkip(
                        container_path=container_path_str,
                        member_name=display_name,
                        reason="max_members_exceeded",
                        details={
                            "members_seen": budget.total_members_seen,
                            "max_members": limits.max_members,
                        },
                    )
                    return

                if member.size <= 0:
                    continue

                if member.size > limits.max_member_bytes:
                    yield ArchiveSafetySkip(
                        container_path=container_path_str,
                        member_name=display_name,
                        reason="max_member_bytes_exceeded",
                        details={
                            "declared_size": member.size,
                            "max_member_bytes": limits.max_member_bytes,
                        },
                    )
                    continue

                remaining_total = limits.max_total_bytes - budget.total_bytes_read
                if remaining_total <= 0 or member.size > remaining_total:
                    yield ArchiveSafetySkip(
                        container_path=container_path_str,
                        member_name=display_name,
                        reason="max_total_bytes_exceeded",
                        details={
                            "total_bytes_read": budget.total_bytes_read,
                            "member_bytes": member.size,
                            "max_total_bytes": limits.max_total_bytes,
                        },
                    )
                    continue

                if is_compressed and (decompressed_in_tar + member.size) >= 4096:
                    est_ratio = (decompressed_in_tar + member.size) / max(
                        source_compressed_size, 1
                    )
                    if est_ratio > limits.max_compression_ratio:
                        yield ArchiveSafetySkip(
                            container_path=container_path_str,
                            member_name=display_name,
                            reason="compression_ratio_exceeded",
                            details={
                                "observed_ratio": round(est_ratio, 2),
                                "max_compression_ratio": limits.max_compression_ratio,
                                "compressed_bytes": source_compressed_size,
                                "uncompressed_bytes": decompressed_in_tar + member.size,
                            },
                        )
                        return

                extracted = tf.extractfile(member)
                if extracted is None:
                    continue
                with extracted:
                    raw_bytes, skip_reason, skip_details = _read_stream_bounded(
                        stream=extracted,
                        max_member_bytes=limits.max_member_bytes,
                        remaining_total_bytes=remaining_total,
                        compressed_size_hint=source_compressed_size if is_compressed else None,
                        max_compression_ratio=limits.max_compression_ratio if is_compressed else None,
                    )

                if skip_reason is not None or raw_bytes is None:
                    yield ArchiveSafetySkip(
                        container_path=container_path_str,
                        member_name=display_name,
                        reason=skip_reason or "max_member_bytes_exceeded",
                        details=skip_details,
                    )
                    continue

                decompressed_in_tar += len(raw_bytes)
                budget.total_bytes_read += len(raw_bytes)
                yield from _dispatch_extracted_member(
                    container_path_str=container_path_str,
                    container_ext=container_ext,
                    container_kind=container_kind,
                    container_extension_mismatch=container_extension_mismatch,
                    raw_member_name=member.name,
                    member_prefix=member_prefix,
                    raw_bytes=raw_bytes,
                    limits=limits,
                    budget=budget,
                    depth=depth,
                )
    except (tarfile.TarError, EOFError, OSError) as exc:
        logger.debug("Skipping non-tar or unreadable compressed file %s: %s", container_path_str, exc)


def _iter_7z_stream(
    *,
    container_path_str: str,
    source_obj: Path | io.BytesIO,
    source_compressed_size: int,
    container_ext: str,
    container_kind: str,
    container_extension_mismatch: bool,
    limits: ArchiveSafetyLimits,
    budget: _ArchiveBudgetState,
    depth: int,
    member_prefix: str,
) -> Iterator[ArchiveImageMember | ArchiveSafetySkip]:
    try:
        import py7zr
        import py7zr.io as py7zr_io
    except ImportError:
        logger.warning(
            "py7zr is not installed; skipping 7z container %s without crashing.",
            container_path_str,
        )
        yield ArchiveSafetySkip(
            container_path=container_path_str,
            member_name=member_prefix or Path(container_path_str).name,
            reason="7z_adapter_unavailable",
            details={"hint": "Install py7zr in backend/.venv to inspect .7z containers."},
        )
        return

    try:
        if isinstance(source_obj, io.BytesIO):
            source_obj.seek(0)
        with py7zr.SevenZipFile(source_obj, mode="r") as zf:
            infos = sorted(zf.list(), key=lambda i: i.filename)
            safe_targets: list[Any] = []
            planned_bytes = 0

            for info in infos:
                if info.is_directory:
                    continue

                sanitized_name, _ = sanitize_archive_member_path(info.filename)
                display_name = (
                    f"{member_prefix}::{sanitized_name}" if member_prefix else sanitized_name
                )

                budget.total_members_seen += 1
                if budget.total_members_seen > limits.max_members:
                    yield ArchiveSafetySkip(
                        container_path=container_path_str,
                        member_name=display_name,
                        reason="max_members_exceeded",
                        details={
                            "members_seen": budget.total_members_seen,
                            "max_members": limits.max_members,
                        },
                    )
                    break

                uncompressed = int(getattr(info, "uncompressed", 0) or 0)
                if uncompressed <= 0:
                    continue

                compressed_ref = int(getattr(info, "compressed", 0) or 0) or source_compressed_size
                if uncompressed >= 4096:
                    ratio = uncompressed / max(compressed_ref, 1)
                    if ratio > limits.max_compression_ratio:
                        yield ArchiveSafetySkip(
                            container_path=container_path_str,
                            member_name=display_name,
                            reason="compression_ratio_exceeded",
                            details={
                                "declared_ratio": round(ratio, 2),
                                "max_compression_ratio": limits.max_compression_ratio,
                                "compressed_bytes": compressed_ref,
                                "uncompressed_bytes": uncompressed,
                            },
                        )
                        continue

                if uncompressed > limits.max_member_bytes:
                    yield ArchiveSafetySkip(
                        container_path=container_path_str,
                        member_name=display_name,
                        reason="max_member_bytes_exceeded",
                        details={
                            "declared_size": uncompressed,
                            "max_member_bytes": limits.max_member_bytes,
                        },
                    )
                    continue

                remaining_total = limits.max_total_bytes - (budget.total_bytes_read + planned_bytes)
                if remaining_total <= 0 or uncompressed > remaining_total:
                    yield ArchiveSafetySkip(
                        container_path=container_path_str,
                        member_name=display_name,
                        reason="max_total_bytes_exceeded",
                        details={
                            "total_bytes_read": budget.total_bytes_read + planned_bytes,
                            "member_bytes": uncompressed,
                            "max_total_bytes": limits.max_total_bytes,
                        },
                    )
                    continue

                planned_bytes += uncompressed
                safe_targets.append(info)

            if not safe_targets:
                return

            remaining_cap = max(1, limits.max_total_bytes - budget.total_bytes_read)
            factory = py7zr_io.BytesIOFactory(limit=remaining_cap)
            try:
                zf.extract(targets=[t.filename for t in safe_targets], factory=factory)
            except py7zr_io.BufferOverflow:
                yield ArchiveSafetySkip(
                    container_path=container_path_str,
                    member_name=member_prefix or Path(container_path_str).name,
                    reason="max_total_bytes_exceeded",
                    details={"max_total_bytes": limits.max_total_bytes},
                )
                return

            for info in safe_targets:
                product = factory.products.get(info.filename)
                if product is None:
                    continue
                raw_bytes = product.read()
                if len(raw_bytes) > limits.max_member_bytes:
                    sanitized_name, _ = sanitize_archive_member_path(info.filename)
                    yield ArchiveSafetySkip(
                        container_path=container_path_str,
                        member_name=f"{member_prefix}::{sanitized_name}"
                        if member_prefix
                        else sanitized_name,
                        reason="max_member_bytes_exceeded",
                        details={
                            "bytes_read": len(raw_bytes),
                            "max_member_bytes": limits.max_member_bytes,
                        },
                    )
                    continue

                budget.total_bytes_read += len(raw_bytes)
                yield from _dispatch_extracted_member(
                    container_path_str=container_path_str,
                    container_ext=container_ext,
                    container_kind=container_kind,
                    container_extension_mismatch=container_extension_mismatch,
                    raw_member_name=info.filename,
                    member_prefix=member_prefix,
                    raw_bytes=raw_bytes,
                    limits=limits,
                    budget=budget,
                    depth=depth,
                )
    except Exception as exc:
        logger.warning("Skipping corrupt or unreadable 7z archive %s: %s", container_path_str, exc)


def _iter_archive_bytes(
    *,
    container_path_str: str,
    source_obj: Path | io.BytesIO,
    source_compressed_size: int,
    detected_mime: str,
    container_ext: str,
    container_kind: str,
    container_extension_mismatch: bool,
    limits: ArchiveSafetyLimits,
    budget: _ArchiveBudgetState,
    depth: int,
    member_prefix: str,
) -> Iterator[ArchiveImageMember | ArchiveSafetySkip]:
    if detected_mime in _ZIP_MIMES:
        yield from _iter_zip_stream(
            container_path_str=container_path_str,
            source_obj=source_obj,
            container_ext=container_ext,
            container_kind=container_kind,
            container_extension_mismatch=container_extension_mismatch,
            limits=limits,
            budget=budget,
            depth=depth,
            member_prefix=member_prefix,
        )
    elif detected_mime in _TAR_MIMES:
        yield from _iter_tar_stream(
            container_path_str=container_path_str,
            source_obj=source_obj,
            source_compressed_size=source_compressed_size,
            detected_mime=detected_mime,
            container_ext=container_ext,
            container_kind=container_kind,
            container_extension_mismatch=container_extension_mismatch,
            limits=limits,
            budget=budget,
            depth=depth,
            member_prefix=member_prefix,
        )
    elif detected_mime in _7Z_MIMES:
        yield from _iter_7z_stream(
            container_path_str=container_path_str,
            source_obj=source_obj,
            source_compressed_size=source_compressed_size,
            container_ext=container_ext,
            container_kind=container_kind,
            container_extension_mismatch=container_extension_mismatch,
            limits=limits,
            budget=budget,
            depth=depth,
            member_prefix=member_prefix,
        )


def iter_archive_images(
    archive_path: Path | str,
    detected_mime: str = "application/zip",
    container_extension_mismatch: bool = False,
    limits: ArchiveSafetyLimits | None = None,
) -> Iterator[ArchiveImageMember | ArchiveSafetySkip]:
    """Stream images (and auditable safety skips) from ZIP, OOXML, TAR.*, or 7z strictly in memory."""
    path = Path(archive_path)
    active_limits = limits or ArchiveSafetyLimits()
    container_ext = path.suffix.lower()
    container_kind = _detect_container_kind(detected_mime, container_ext)
    try:
        compressed_size = path.stat().st_size
    except OSError:
        compressed_size = 0

    budget = _ArchiveBudgetState()
    yield from _iter_archive_bytes(
        container_path_str=str(path),
        source_obj=path,
        source_compressed_size=compressed_size,
        detected_mime=detected_mime,
        container_ext=container_ext,
        container_kind=container_kind,
        container_extension_mismatch=container_extension_mismatch,
        limits=active_limits,
        budget=budget,
        depth=1,
        member_prefix="",
    )


def iter_zip_images(
    zip_path: Path | str,
    container_extension_mismatch: bool = False,
    limits: ArchiveSafetyLimits | None = None,
) -> Iterator[ArchiveImageMember]:
    """Backward-compatible helper yielding only ArchiveImageMember items from a ZIP/OOXML file."""
    for entry in iter_archive_images(
        archive_path=zip_path,
        detected_mime="application/zip",
        container_extension_mismatch=container_extension_mismatch,
        limits=limits,
    ):
        if isinstance(entry, ArchiveImageMember):
            yield entry


def _read_single_layer_member(source_obj: Path | io.BytesIO, detected_mime: str, target_name: str) -> bytes:
    """Read one exact or sanitized-matching member from a single archive layer in memory."""
    if detected_mime in _ZIP_MIMES:
        with zipfile.ZipFile(source_obj, mode="r") as zf:
            try:
                return zf.read(target_name)
            except KeyError:
                for info in zf.infolist():
                    sanitized, _ = sanitize_archive_member_path(info.filename)
                    if sanitized == target_name:
                        return zf.read(info)
                raise FileNotFoundError(f"ZIP member not found: {target_name}")

    if detected_mime in _TAR_MIMES:
        open_kwargs: dict[str, Any] = {"mode": "r:*"}
        if isinstance(source_obj, Path):
            open_kwargs["name"] = source_obj
        else:
            source_obj.seek(0)
            open_kwargs["fileobj"] = source_obj
        with tarfile.open(**open_kwargs) as tf:
            for member in tf:
                if not member.isfile():
                    continue
                sanitized, _ = sanitize_archive_member_path(member.name)
                if member.name == target_name or sanitized == target_name:
                    extracted = tf.extractfile(member)
                    if extracted is not None:
                        return extracted.read()
            raise FileNotFoundError(f"TAR member not found: {target_name}")

    if detected_mime in _7Z_MIMES:
        import py7zr
        import py7zr.io as py7zr_io

        if isinstance(source_obj, io.BytesIO):
            source_obj.seek(0)
        with py7zr.SevenZipFile(source_obj, mode="r") as zf:
            matched_name: str | None = None
            for info in zf.list():
                sanitized, _ = sanitize_archive_member_path(info.filename)
                if info.filename == target_name or sanitized == target_name:
                    matched_name = info.filename
                    break
            if matched_name is None:
                raise FileNotFoundError(f"7z member not found: {target_name}")
            factory = py7zr_io.BytesIOFactory(limit=100 * 1024 * 1024)
            zf.extract(targets=[matched_name], factory=factory)
            return factory.products[matched_name].read()

    raise ValueError(f"Unsupported archive MIME type for preview lookup: {detected_mime}")


def read_archive_member_bytes(
    archive_path: Path | str,
    member_path: str,
    raw_member_path: str | None = None,
) -> bytes:
    """Read a specific member (including nested `::` chains) from ZIP, OOXML, TAR.*, or 7z in memory."""
    path = Path(archive_path)
    guessed = inspect_magic_bytes(path)
    if guessed is None:
        raise ValueError(f"Unable to identify archive format: {path}")
    current_mime = guessed[0]

    chain_str = raw_member_path or member_path
    segments = [seg for seg in chain_str.split("::") if seg]
    if not segments:
        raise ValueError(f"Empty archive member path for {path}")

    current_source: Path | io.BytesIO = path
    raw_bytes: bytes = b""
    for idx, seg in enumerate(segments):
        raw_bytes = _read_single_layer_member(current_source, current_mime, seg)
        if idx < len(segments) - 1:
            inner_guess = inspect_magic_bytes(raw_bytes)
            if inner_guess is None:
                raise ValueError(f"Unable to identify nested archive segment '{seg}' in {path}")
            current_mime = inner_guess[0]
            current_source = io.BytesIO(raw_bytes)
    return raw_bytes


def read_zip_member_bytes(zip_path: Path | str, member_path: str) -> bytes:
    """Read a specific member from a ZIP archive strictly in memory."""
    return read_archive_member_bytes(zip_path, member_path)


def _safe_video_fps(cap: cv2.VideoCapture) -> float:
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if math.isnan(fps) or math.isinf(fps) or fps <= 0.0 or fps > 240.0:
        return 25.0
    return fps


def iter_video_frames(
    video_path: Path | str,
    sample_fps: float = 1.0,
) -> Iterator[VideoFrameSample]:
    """Sample frames from a video read-only at `sample_fps` and yield RGB arrays + timestamps."""
    path = Path(video_path)
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        logger.warning("OpenCV could not open video file: %s", path)
        cap.release()
        return

    try:
        native_fps = _safe_video_fps(cap)
        frame_step = max(1, int(round(native_fps / sample_fps))) if sample_fps > 0 else 1

        frame_idx = 0
        while True:
            grabbed = cap.grab()
            if not grabbed:
                break

            if frame_idx % frame_step == 0:
                ok, frame_bgr = cap.retrieve()
                if ok and frame_bgr is not None and frame_bgr.size > 0:
                    timestamp_ms = int(round((frame_idx / native_fps) * 1000.0))
                    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                    yield VideoFrameSample(
                        frame_index=frame_idx,
                        frame_timestamp_ms=timestamp_ms,
                        image_rgb=frame_rgb,
                    )

            frame_idx += 1
    finally:
        cap.release()


def extract_video_frame_at_ms(video_path: Path | str, timestamp_ms: int) -> np.ndarray:
    """Extract a single RGB video frame at the requested timestamp (in milliseconds)."""
    path = Path(video_path)
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        raise FileNotFoundError(f"Unable to open video file: {path}")

    try:
        native_fps = _safe_video_fps(cap)
        target_frame = max(0, int(round((timestamp_ms / 1000.0) * native_fps)))

        cap.set(cv2.CAP_PROP_POS_FRAMES, float(target_frame))
        ok, frame_bgr = cap.read()
        if ok and frame_bgr is not None and frame_bgr.size > 0:
            return cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

        cap.set(cv2.CAP_PROP_POS_FRAMES, 0.0)
        last_good: np.ndarray | None = None
        current_idx = 0
        while current_idx <= target_frame:
            ok, frame_bgr = cap.read()
            if not ok or frame_bgr is None:
                break
            last_good = frame_bgr
            if current_idx == target_frame:
                return cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            current_idx += 1

        if last_good is not None:
            return cv2.cvtColor(last_good, cv2.COLOR_BGR2RGB)
        raise ValueError(f"Could not extract frame at {timestamp_ms}ms from {path}")
    finally:
        cap.release()
