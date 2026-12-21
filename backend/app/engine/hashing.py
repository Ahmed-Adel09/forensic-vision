"""Streaming SHA-256 cryptographic hashing utilities for forensic chain of custody."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import BinaryIO

DEFAULT_CHUNK_SIZE = 1024 * 1024  # 1 MiB streaming chunks


def sha256_bytes(data: bytes | bytearray | memoryview) -> str:
    """Compute SHA-256 hex digest of an in-memory bytes buffer."""
    return hashlib.sha256(data).hexdigest()


def sha256_stream(stream: BinaryIO, chunk_size: int = DEFAULT_CHUNK_SIZE) -> str:
    """Compute SHA-256 hex digest from a readable binary stream without loading all into RAM."""
    digest = hashlib.sha256()
    while True:
        chunk = stream.read(chunk_size)
        if not chunk:
            break
        digest.update(chunk)
    return digest.hexdigest()


def sha256_file(path: Path | str, chunk_size: int = DEFAULT_CHUNK_SIZE) -> str:
    """Compute streaming SHA-256 hex digest of a file opened strictly read-only."""
    file_path = Path(path)
    with file_path.open("rb") as fh:
        return sha256_stream(fh, chunk_size=chunk_size)


def sha256_model(model_path: Path | str) -> str:
    """Verify an ONNX model file exists and compute its streaming SHA-256 hex digest."""
    resolved = Path(model_path)
    if not resolved.is_file():
        raise FileNotFoundError(f"ONNX model file not found: {resolved}")
    return sha256_file(resolved)
