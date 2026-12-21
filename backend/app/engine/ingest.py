"""Read-only recursive evidence discovery using magic-byte inspection."""

from __future__ import annotations

import logging
import os
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import filetype

logger = logging.getLogger(__name__)

MediaCategory = Literal["image", "video", "archive", "disk_image"]

# OOXML / OpenDocument / standard ZIP-based container formats that legitimately carry ZIP magic bytes
OFFICE_ZIP_EXTENSIONS: frozenset[str] = frozenset(
    {
        "pptx",
        "docx",
        "xlsx",
        "pptm",
        "docm",
        "xlsm",
        "odt",
        "ods",
        "odp",
        "epub",
        "jar",
    }
)

# Raw forensic disk image extensions handled by the pluggable read-only disk image adapter
RAW_DISK_IMAGE_EXTENSIONS: frozenset[str] = frozenset({"dd", "raw", "img"})

# Canonical normalized extensions (lowercase, no leading dot) per magic-byte MIME type
MIME_TO_EXTENSIONS: dict[str, frozenset[str]] = {
    # Images
    "image/jpeg": frozenset({"jpg", "jpeg", "jpe", "jfif"}),
    "image/png": frozenset({"png"}),
    "image/webp": frozenset({"webp"}),
    "image/bmp": frozenset({"bmp", "dib"}),
    "image/tiff": frozenset({"tif", "tiff"}),
    "image/gif": frozenset({"gif"}),
    "image/heic": frozenset({"heic"}),
    "image/heif": frozenset({"heif"}),
    "image/avif": frozenset({"avif"}),
    # Videos
    "video/mp4": frozenset({"mp4", "m4v"}),
    "video/x-m4v": frozenset({"m4v", "mp4"}),
    "video/x-matroska": frozenset({"mkv"}),
    "video/quicktime": frozenset({"mov", "qt"}),
    "video/x-msvideo": frozenset({"avi"}),
    "video/webm": frozenset({"webm"}),
    "video/mpeg": frozenset({"mpg", "mpeg"}),
    "video/3gpp": frozenset({"3gp"}),
    "video/x-flv": frozenset({"flv"}),
    # Archives & ZIP-based OOXML / OpenDocument / EPUB / TAR / 7z containers
    "application/zip": frozenset({"zip", *OFFICE_ZIP_EXTENSIONS}),
    "application/vnd.openxmlformats-officedocument.presentationml.presentation": frozenset(
        {"pptx", "pptm"}
    ),
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": frozenset(
        {"docx", "docm"}
    ),
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet": frozenset(
        {"xlsx", "xlsm"}
    ),
    "application/vnd.oasis.opendocument.text": frozenset({"odt"}),
    "application/vnd.oasis.opendocument.spreadsheet": frozenset({"ods"}),
    "application/vnd.oasis.opendocument.presentation": frozenset({"odp"}),
    "application/epub+zip": frozenset({"epub"}),
    "application/x-tar": frozenset({"tar"}),
    "application/gzip": frozenset({"gz", "tgz", "tar.gz"}),
    "application/x-bzip2": frozenset({"bz2", "tbz2", "tbz", "tar.bz2"}),
    "application/x-xz": frozenset({"xz", "txz", "tar.xz"}),
    "application/x-7z-compressed": frozenset({"7z"}),
}

SUPPORTED_IMAGE_MIMES: frozenset[str] = frozenset(
    mime for mime in MIME_TO_EXTENSIONS if mime.startswith("image/")
)
SUPPORTED_VIDEO_MIMES: frozenset[str] = frozenset(
    mime for mime in MIME_TO_EXTENSIONS if mime.startswith("video/")
)
SUPPORTED_ARCHIVE_MIMES: frozenset[str] = frozenset(
    {
        "application/zip",
        "application/vnd.openxmlformats-officedocument.presentationml.presentation",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        "application/vnd.oasis.opendocument.text",
        "application/vnd.oasis.opendocument.spreadsheet",
        "application/vnd.oasis.opendocument.presentation",
        "application/epub+zip",
        "application/x-tar",
        "application/gzip",
        "application/x-bzip2",
        "application/x-xz",
        "application/x-7z-compressed",
    }
)


@dataclass(frozen=True)
class DiscoveredFile:
    """Metadata for a single media, archive, or raw disk image discovered read-only."""

    path: Path
    category: MediaCategory
    detected_mime: str
    file_extension: str
    extension_mismatch: bool
    file_size_bytes: int


def normalize_extension(file_extension: str) -> str:
    """Normalize a file extension to lowercase without any leading dot (e.g. '.PNG' -> 'png')."""
    return file_extension.strip().lower().lstrip(".")


def is_office_zip_extension(file_extension: str) -> bool:
    """Return True if the extension belongs to a known ZIP-based Office/document container."""
    return normalize_extension(file_extension) in OFFICE_ZIP_EXTENSIONS


def is_raw_disk_image_extension(file_extension: str) -> bool:
    """Return True if the extension is a raw forensic disk image (.dd, .raw, .img)."""
    return normalize_extension(file_extension) in RAW_DISK_IMAGE_EXTENSIONS


def classify_mime(detected_mime: str) -> MediaCategory | None:
    """Map a detected MIME type to an ingestable forensic media category."""
    normalized = detected_mime.lower().strip()
    if normalized in SUPPORTED_IMAGE_MIMES:
        return "image"
    if normalized in SUPPORTED_VIDEO_MIMES:
        return "video"
    if normalized in SUPPORTED_ARCHIVE_MIMES:
        return "archive"
    return None


def is_extension_mismatch(
    file_extension: str, detected_mime: str, fallback_extension: str | None = None
) -> bool:
    """Return True when the normalized file extension contradicts its magic-byte MIME type."""
    normalized_ext = normalize_extension(file_extension)
    normalized_mime = detected_mime.lower().strip()
    expected = MIME_TO_EXTENSIONS.get(normalized_mime)
    if expected is None and fallback_extension:
        norm_fallback = normalize_extension(fallback_extension)
        if norm_fallback:
            expected = frozenset({norm_fallback})
    if not expected:
        return False
    return normalized_ext not in expected


def inspect_magic_bytes(data_or_path: Path | bytes) -> tuple[str, str] | None:
    """Identify (mime, extension) purely from file header magic bytes without trusting filename."""
    try:
        # Read 512 bytes so POSIX tar 'ustar' magic at offset 257..263 is always captured
        if isinstance(data_or_path, Path):
            with data_or_path.open("rb") as fh:
                header = fh.read(512)
            if not header:
                return None
            kind = filetype.guess(header)
        else:
            if not data_or_path:
                return None
            kind = filetype.guess(data_or_path[:512])
    except OSError as exc:
        logger.warning("Unable to inspect magic bytes for %s: %s", data_or_path, exc)
        return None

    if kind is None:
        return None
    return kind.mime.lower(), normalize_extension(kind.extension)


def discover_evidence_files(target_dir: Path | str) -> list[DiscoveredFile]:
    """Recursively walk target_dir read-only and return all verified media/archive/disk files."""
    return list(iter_evidence_files(target_dir))


def iter_evidence_files(target_dir: Path | str) -> Iterator[DiscoveredFile]:
    """Yield DiscoveredFile entries in deterministic sorted order using magic-byte detection."""
    root = Path(target_dir).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Target evidence directory does not exist: {root}")

    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames.sort()
        filenames.sort()
        base = Path(dirpath)

        for filename in filenames:
            file_path = base / filename
            if not file_path.is_file():
                continue

            try:
                file_size = file_path.stat().st_size
            except OSError as exc:
                logger.warning("Skipping unreadable file %s: %s", file_path, exc)
                continue

            if file_size == 0:
                continue

            actual_ext = file_path.suffix.lower()
            guessed = inspect_magic_bytes(file_path)
            if guessed is not None:
                detected_mime, guessed_ext = guessed
                category = classify_mime(detected_mime)
                if category is not None:
                    mismatch = is_extension_mismatch(
                        file_extension=actual_ext,
                        detected_mime=detected_mime,
                        fallback_extension=guessed_ext,
                    )
                    yield DiscoveredFile(
                        path=file_path,
                        category=category,
                        detected_mime=detected_mime,
                        file_extension=actual_ext,
                        extension_mismatch=mismatch,
                        file_size_bytes=file_size,
                    )
                    continue

            # Pluggable raw forensic disk image detection (.dd / .raw / .img)
            if is_raw_disk_image_extension(actual_ext):
                yield DiscoveredFile(
                    path=file_path,
                    category="disk_image",
                    detected_mime="application/octet-stream",
                    file_extension=actual_ext,
                    extension_mismatch=False,
                    file_size_bytes=file_size,
                )
