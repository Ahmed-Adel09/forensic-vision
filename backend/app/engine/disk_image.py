"""Pluggable read-only raw forensic disk image (.dd / .raw / .img) adapter via optional pytsk3."""

from __future__ import annotations

import importlib
import importlib.util
import io
import logging
import posixpath
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.engine.extractors import (
    ArchiveImageMember,
    ArchiveSafetyLimits,
    ArchiveSafetySkip,
    _ArchiveBudgetState,
    _iter_archive_bytes,
    sanitize_archive_member_path,
)
from app.engine.hashing import sha256_bytes
from app.engine.ingest import (
    SUPPORTED_ARCHIVE_MIMES,
    SUPPORTED_IMAGE_MIMES,
    inspect_magic_bytes,
    is_extension_mismatch,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DiskImageAdapterUnavailable:
    """Audit notification emitted when a .dd/.raw/.img is seen but pytsk3 is unavailable."""

    source_path: str
    reason: str


@dataclass(frozen=True)
class DiskImageFileMember:
    """In-memory media artifact extracted read-only from a forensic raw disk image."""

    internal_path: str
    raw_bytes: bytes
    detected_mime: str
    file_extension: str
    extension_mismatch: bool
    file_size_bytes: int
    member_sha256: str
    partition_index: int
    partition_offset_bytes: int


def is_pytsk3_available() -> bool:
    """Return True if optional `pytsk3` is importable in the current environment."""
    try:
        return importlib.util.find_spec("pytsk3") is not None
    except (ImportError, ValueError):
        return False


def _load_pytsk3() -> Any | None:
    if not is_pytsk3_available():
        return None
    try:
        return importlib.import_module("pytsk3")
    except Exception as exc:
        logger.warning("Failed to import optional pytsk3 module: %s", exc)
        return None


def _iter_fs_files(
    pytsk3: Any,
    fs_info: Any,
    directory: Any,
    current_path: str,
    visited_inodes: set[int],
) -> Iterator[tuple[str, Any]]:
    """Recursively walk allocated files in a pytsk3 FS_Info strictly read-only."""
    for entry in directory:
        if entry is None or entry.info is None or entry.info.name is None:
            continue
        raw_name = entry.info.name.name
        if not raw_name:
            continue
        name = (
            raw_name.decode("utf-8", errors="replace")
            if isinstance(raw_name, bytes)
            else str(raw_name)
        )
        if name in {".", ".."}:
            continue

        meta = entry.info.meta
        if meta is None:
            continue

        # Skip unallocated / deleted entries when walking active filesystem hierarchy
        name_flags = getattr(entry.info.name, "flags", 0)
        alloc_flag = getattr(pytsk3, "TSK_FS_NAME_FLAG_ALLOC", 1)
        if name_flags and not (name_flags & alloc_flag):
            continue

        entry_path = posixpath.join(current_path, name)
        meta_type = getattr(meta, "type", None)
        dir_type = getattr(pytsk3, "TSK_FS_META_TYPE_DIR", 2)
        reg_type = getattr(pytsk3, "TSK_FS_META_TYPE_REG", 1)
        inode = int(getattr(meta, "addr", 0) or 0)

        if meta_type == dir_type:
            if inode and inode in visited_inodes:
                continue
            if inode:
                visited_inodes.add(inode)
            try:
                sub_dir = entry.as_directory()
            except OSError:
                continue
            yield from _iter_fs_files(pytsk3, fs_info, sub_dir, entry_path, visited_inodes)
        elif meta_type == reg_type:
            yield entry_path, entry


def _read_tsk_file_bounded(
    entry: Any,
    max_bytes: int,
    chunk_size: int = 65536,
) -> tuple[bytes | None, int]:
    """Read a pytsk3 file object strictly in memory up to `max_bytes`."""
    size = int(getattr(entry.info.meta, "size", 0) or 0)
    if size <= 0:
        return b"", 0
    if size > max_bytes:
        return None, size

    buf = bytearray()
    offset = 0
    while offset < size:
        to_read = min(chunk_size, size - offset)
        data = entry.read_random(offset, to_read)
        if not data:
            break
        buf.extend(data)
        offset += len(data)
        if len(buf) > max_bytes:
            return None, len(buf)
    return bytes(buf), len(buf)


def _discover_fs_partitions(pytsk3: Any, img_info: Any) -> list[tuple[int, int, Any]]:
    """Open allocated filesystem partitions inside a raw disk image (or single raw FS at offset 0)."""
    filesystems: list[tuple[int, int, Any]] = []
    try:
        vol_info = pytsk3.Volume_Info(img_info)
        block_size = int(getattr(vol_info.info, "block_size", 512) or 512)
        alloc_flag = getattr(pytsk3, "TSK_VS_PART_FLAG_ALLOC", 1)
        part_idx = 0
        for part in vol_info:
            if not (getattr(part, "flags", 0) & alloc_flag):
                continue
            offset = int(part.start) * block_size
            try:
                fs_info = pytsk3.FS_Info(img_info, offset=offset)
                filesystems.append((part_idx, offset, fs_info))
                part_idx += 1
            except OSError:
                continue
    except OSError:
        # No partition table -> try mounting offset 0 directly as a raw filesystem image (e.g. FAT/ext)
        try:
            fs_info = pytsk3.FS_Info(img_info, offset=0)
            filesystems.append((0, 0, fs_info))
        except OSError as exc:
            logger.debug("Unable to parse filesystem inside raw disk image: %s", exc)

    return filesystems


def iter_disk_image_files(
    disk_path: Path | str,
    limits: ArchiveSafetyLimits | None = None,
) -> Iterator[DiskImageFileMember | ArchiveImageMember | ArchiveSafetySkip | DiskImageAdapterUnavailable]:
    """Stream supported images and archives from a read-only .dd/.raw/.img disk image."""
    path = Path(disk_path)
    pytsk3 = _load_pytsk3()
    if pytsk3 is None:
        logger.warning(
            "pytsk3 is not installed; skipping raw disk image %s and logging audit notice.",
            path,
        )
        yield DiskImageAdapterUnavailable(
            source_path=str(path),
            reason="pytsk3_not_installed",
        )
        return

    active_limits = limits or ArchiveSafetyLimits()
    budget = _ArchiveBudgetState()

    try:
        img_info = pytsk3.Img_Info(str(path))
    except OSError as exc:
        logger.warning("Unable to open raw disk image %s: %s", path, exc)
        return

    partitions = _discover_fs_partitions(pytsk3, img_info)
    if not partitions:
        logger.info("No readable filesystem partitions found inside disk image %s", path)
        return

    for part_idx, offset_bytes, fs_info in partitions:
        try:
            root_dir = fs_info.open_dir(path="/")
        except OSError as exc:
            logger.warning("Cannot open root directory of partition %d in %s: %s", part_idx, path, exc)
            continue

        visited: set[int] = set()
        for rel_fs_path, entry in _iter_fs_files(pytsk3, fs_info, root_dir, "/", visited):
            sanitized, _ = sanitize_archive_member_path(rel_fs_path)
            internal_id = f"part{part_idx}/{sanitized}"

            budget.total_members_seen += 1
            if budget.total_members_seen > active_limits.max_members:
                yield ArchiveSafetySkip(
                    container_path=str(path),
                    member_name=internal_id,
                    reason="max_members_exceeded",
                    details={"max_members": active_limits.max_members},
                )
                return

            remaining_total = active_limits.max_total_bytes - budget.total_bytes_read
            if remaining_total <= 0:
                yield ArchiveSafetySkip(
                    container_path=str(path),
                    member_name=internal_id,
                    reason="max_total_bytes_exceeded",
                    details={"max_total_bytes": active_limits.max_total_bytes},
                )
                return

            raw_bytes, declared_or_read = _read_tsk_file_bounded(
                entry, max_bytes=min(active_limits.max_member_bytes, remaining_total)
            )
            if raw_bytes is None:
                reason = (
                    "max_member_bytes_exceeded"
                    if declared_or_read > active_limits.max_member_bytes
                    else "max_total_bytes_exceeded"
                )
                yield ArchiveSafetySkip(
                    container_path=str(path),
                    member_name=internal_id,
                    reason=reason,
                    details={"file_size": declared_or_read},
                )
                continue

            if not raw_bytes:
                continue

            guessed = inspect_magic_bytes(raw_bytes)
            if guessed is None:
                continue

            detected_mime, guessed_ext = guessed
            budget.total_bytes_read += len(raw_bytes)

            if detected_mime in SUPPORTED_IMAGE_MIMES:
                ext = Path(sanitized).suffix.lower()
                mismatch = is_extension_mismatch(
                    file_extension=ext,
                    detected_mime=detected_mime,
                    fallback_extension=guessed_ext,
                )
                yield DiskImageFileMember(
                    internal_path=internal_id,
                    raw_bytes=raw_bytes,
                    detected_mime=detected_mime,
                    file_extension=ext,
                    extension_mismatch=mismatch,
                    file_size_bytes=len(raw_bytes),
                    member_sha256=sha256_bytes(raw_bytes),
                    partition_index=part_idx,
                    partition_offset_bytes=offset_bytes,
                )
            elif detected_mime in SUPPORTED_ARCHIVE_MIMES:
                ext = Path(sanitized).suffix.lower()
                arch_mismatch = is_extension_mismatch(
                    file_extension=ext,
                    detected_mime=detected_mime,
                    fallback_extension=guessed_ext,
                )
                yield from _iter_archive_bytes(
                    container_path_str=str(path),
                    source_obj=io.BytesIO(raw_bytes),
                    source_compressed_size=len(raw_bytes),
                    detected_mime=detected_mime,
                    container_ext=ext,
                    container_kind="disk_image_archive",
                    container_extension_mismatch=arch_mismatch,
                    limits=active_limits,
                    budget=budget,
                    depth=1,
                    member_prefix=internal_id,
                )


def read_disk_image_member_bytes(disk_path: Path | str, internal_path: str) -> bytes:
    """Read one internal file path (`part0/dir/file.jpg`) strictly read-only from a raw disk image."""
    pytsk3 = _load_pytsk3()
    if pytsk3 is None:
        raise RuntimeError("pytsk3 is required to preview files inside raw disk images.")

    path = Path(disk_path)
    parts = internal_path.lstrip("/").split("/", 1)
    if len(parts) != 2 or not parts[0].startswith("part"):
        raise ValueError(f"Invalid disk image internal path: {internal_path}")

    part_idx = int(parts[0].removeprefix("part"))
    fs_rel = "/" + parts[1]

    img_info = pytsk3.Img_Info(str(path))
    partitions = _discover_fs_partitions(pytsk3, img_info)
    target_fs = next((fs for idx, _, fs in partitions if idx == part_idx), None)
    if target_fs is None:
        raise FileNotFoundError(f"Partition {part_idx} not found in {path}")

    tsk_file = target_fs.open(path=fs_rel)
    raw, _ = _read_tsk_file_bounded(tsk_file, max_bytes=100 * 1024 * 1024)
    if raw is None:
        raise ValueError(f"Disk image member exceeds preview size cap: {internal_path}")
    return raw
