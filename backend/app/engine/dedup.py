"""Deterministic 64-bit perceptual difference hashing (dHash) and visual burst clustering."""

from __future__ import annotations

import numpy as np
from PIL import Image


def compute_dhash(image_rgb: np.ndarray, hash_size: int = 8) -> str:
    """Compute a deterministic 64-bit perceptual dHash (16-char lowercase hex) from an RGB array."""
    if hash_size != 8:
        raise ValueError("Forensic Vision dHash uses fixed 64-bit (hash_size=8) digests.")
    if image_rgb.ndim < 2 or image_rgb.shape[0] <= 0 or image_rgb.shape[1] <= 0:
        raise ValueError("Cannot compute dHash on empty image array.")

    gray = Image.fromarray(image_rgb, mode="RGB").convert("L")
    resized = gray.resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
    pixels = np.asarray(resized, dtype=np.int16)

    # Compare each pixel with its immediate left neighbor -> 8 x 8 = 64 bits
    diff = pixels[:, 1:] > pixels[:, :-1]
    bits = diff.reshape(-1)

    value = 0
    for bit in bits:
        value = (value << 1) | int(bool(bit))
    return f"{value:016x}"


def normalize_dhash(raw: str) -> str:
    """Validate and normalize a 16-character hexadecimal 64-bit dHash string."""
    cleaned = raw.strip().lower()
    if len(cleaned) != 16:
        raise ValueError(f"Expected 16-character hex dHash, got length {len(cleaned)}")
    try:
        int(cleaned, 16)
    except ValueError as exc:
        raise ValueError(f"Invalid hexadecimal dHash: {raw!r}") from exc
    return cleaned


def hamming_distance(dhash_a: str, dhash_b: str) -> int:
    """Return the bitwise Hamming distance (0..64) between two 64-bit hex dHash strings."""
    int_a = int(normalize_dhash(dhash_a), 16)
    int_b = int(normalize_dhash(dhash_b), 16)
    return (int_a ^ int_b).bit_count()


class BurstClusterer:
    """Assigns visually near-duplicate artifacts within a case to a shared `cluster_id`."""

    def __init__(
        self,
        hamming_threshold: int = 6,
        existing_clusters: list[tuple[str, str]] | None = None,
    ) -> None:
        self.hamming_threshold = max(0, int(hamming_threshold))
        # Store (cluster_id, representative_dhash_int) in deterministic discovery order
        self._clusters: list[tuple[str, int]] = []
        seen_ids: set[str] = set()
        if existing_clusters:
            for cid, dhash_hex in existing_clusters:
                if not cid or not dhash_hex or cid in seen_ids:
                    continue
                try:
                    self._clusters.append((cid, int(normalize_dhash(dhash_hex), 16)))
                    seen_ids.add(cid)
                except ValueError:
                    continue

    def assign(self, dhash_hex: str) -> str:
        """Return matching existing cluster_id within Hamming threshold, or create a new cluster."""
        norm = normalize_dhash(dhash_hex)
        val = int(norm, 16)

        best_cluster_id: str | None = None
        best_dist = self.hamming_threshold + 1

        for cid, rep_val in self._clusters:
            dist = (val ^ rep_val).bit_count()
            if dist <= self.hamming_threshold and dist < best_dist:
                best_dist = dist
                best_cluster_id = cid
                if dist == 0:
                    break

        if best_cluster_id is not None:
            return best_cluster_id

        new_cid = f"cl_{norm}"
        # Guard against rare theoretical collision if another cluster used the same prefix
        existing_ids = {c for c, _ in self._clusters}
        if new_cid in existing_ids:
            suffix = 1
            while f"{new_cid}_{suffix}" in existing_ids:
                suffix += 1
            new_cid = f"{new_cid}_{suffix}"

        self._clusters.append((new_cid, val))
        return new_cid
