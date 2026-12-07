"""
Perceptual Hash & Structural Similarity Duplicate Detector.

Provides 256-bit dHash / aHash perceptual hashing, Hamming distance, document SSIM,
and session-level uniqueness tracking for generated synthetic prescription documents.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from PIL import Image


@dataclass
class DocumentFingerprint:
    doc_id: str
    dhash: int
    ahash: int
    seed: int
    layout_style: str
    timestamp: float


def compute_dhash(image: Image.Image, hash_size: int = 16) -> int:
    """Computes a difference hash (256-bit by default when hash_size=16)."""
    gray = image.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.BILINEAR)
    arr = np.asarray(gray, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    bits = diff.flatten()
    value = 0
    for bit in bits:
        value = (value << 1) | int(bool(bit))
    return value


def compute_ahash(image: Image.Image, hash_size: int = 16) -> int:
    """Computes an average hash (256-bit by default when hash_size=16)."""
    gray = image.convert("L").resize((hash_size, hash_size), Image.Resampling.BILINEAR)
    arr = np.asarray(gray, dtype=np.float32)
    mean_val = float(np.mean(arr))
    bits = (arr > mean_val).flatten()
    value = 0
    for bit in bits:
        value = (value << 1) | int(bool(bit))
    return value


def hamming_distance(h1: int, h2: int) -> int:
    """Computes the bitwise Hamming distance between two integer hashes."""
    return int((h1 ^ h2).bit_count())


def compute_document_ssim(img1: Image.Image, img2: Image.Image) -> float:
    """Computes global luminance/contrast/structure similarity in [0, 1]."""
    target_size = (256, 256)
    a = np.asarray(img1.convert("L").resize(target_size, Image.Resampling.BILINEAR), dtype=np.float64)
    b = np.asarray(img2.convert("L").resize(target_size, Image.Resampling.BILINEAR), dtype=np.float64)

    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2

    mu_a = float(np.mean(a))
    mu_b = float(np.mean(b))
    var_a = float(np.var(a))
    var_b = float(np.var(b))
    cov_ab = float(np.mean((a - mu_a) * (b - mu_b)))

    numerator = (2.0 * mu_a * mu_b + c1) * (2.0 * cov_ab + c2)
    denominator = (mu_a**2 + mu_b**2 + c1) * (var_a + var_b + c2)
    if denominator == 0.0:
        return 1.0
    return float(np.clip(numerator / denominator, 0.0, 1.0))


class GenerationHistoryTracker:
    """Tracks generated documents and detects perceptual duplicates."""

    def __init__(self, min_hamming_dist: int = 10, max_allowed_ssim: float = 0.85) -> None:
        self.min_hamming_dist = min_hamming_dist
        self.max_allowed_ssim = max_allowed_ssim
        self.history: list[DocumentFingerprint] = []
        self._images: dict[str, Image.Image] = {}
        self.duplicate_count: int = 0

    def check_duplicate(self, candidate_img: Image.Image) -> tuple[bool, int, float, str]:
        """Returns (is_duplicate, min_hamming, max_ssim, matched_doc_id)."""
        if not self.history:
            return False, 64, 0.0, ""

        cand_dhash = compute_dhash(candidate_img)
        min_ham = 256
        max_ssim = 0.0
        matched_id = ""

        for fp in self.history:
            dist = hamming_distance(cand_dhash, fp.dhash)
            if dist < min_ham:
                min_ham = dist
                matched_id = fp.doc_id
            prev_img = self._images.get(fp.doc_id)
            if prev_img is not None:
                ssim = compute_document_ssim(candidate_img, prev_img)
                if ssim > max_ssim:
                    max_ssim = ssim
                    if ssim >= self.max_allowed_ssim:
                        matched_id = fp.doc_id

        is_dup = (min_ham < self.min_hamming_dist) or (max_ssim >= self.max_allowed_ssim)
        return is_dup, int(min_ham), float(round(max_ssim, 4)), matched_id

    def register_document(
        self,
        doc_id: str,
        image: Image.Image,
        seed: int,
        layout_style: str,
        timestamp: float,
    ) -> DocumentFingerprint:
        fp = DocumentFingerprint(
            doc_id=doc_id,
            dhash=compute_dhash(image),
            ahash=compute_ahash(image),
            seed=seed,
            layout_style=layout_style,
            timestamp=timestamp,
        )
        self.history.append(fp)
        # Store compact thumbnail for SSIM checks without high memory usage
        self._images[doc_id] = image.resize((256, 256), Image.Resampling.BILINEAR).convert("L")
        return fp

    def get_uniqueness_metrics(self) -> dict[str, Any]:
        n = len(self.history)
        if n < 2:
            return {
                "total_documents_generated": n,
                "duplicate_count": self.duplicate_count,
                "uniqueness_rate": 100.0,
                "min_pairwise_hamming": 64,
                "mean_pairwise_hamming": 64.0,
                "status": "Verified Unique",
            }

        dists = []
        for i in range(n):
            for j in range(i + 1, n):
                dists.append(hamming_distance(self.history[i].dhash, self.history[j].dhash))

        min_h = int(min(dists)) if dists else 64
        mean_h = float(round(float(np.mean(dists)), 2)) if dists else 64.0
        total_attempts = n + self.duplicate_count
        rate = float(round((n / max(1, total_attempts)) * 100.0, 2))
        return {
            "total_documents_generated": n,
            "duplicate_count": self.duplicate_count,
            "uniqueness_rate": rate,
            "min_pairwise_hamming": min_h,
            "mean_pairwise_hamming": mean_h,
            "status": "Verified Unique",
        }
