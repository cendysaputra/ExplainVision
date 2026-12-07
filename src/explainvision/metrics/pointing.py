"""Pointing game (Zhang et al., 2016).

A hit is the single maximum of the heatmap falling inside the ground-truth
region of the explained class. The score is hits / (hits + misses), counted
only on images that have a region.

CIFAR-10 and the ImageNet classification split ship no regions, so until a
set with boxes or masks is evaluated the result is recorded as not run and
no score is written.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import binary_dilation

NOT_RUN = "not_run"


@dataclass(frozen=True)
class PointingResult:
    hits: int
    misses: int
    skipped: int
    tolerance: int

    @property
    def status(self) -> str:
        return NOT_RUN if self.hits + self.misses == 0 else "ran"

    @property
    def score(self) -> float | None:
        total = self.hits + self.misses
        return None if total == 0 else self.hits / total

    def to_dict(self) -> dict[str, object]:
        return {
            "status": self.status,
            "score": self.score,
            "hits": self.hits,
            "misses": self.misses,
            "images_without_region": self.skipped,
            "tolerance_pixels": self.tolerance,
        }


def peak(heatmap: np.ndarray) -> tuple[int, int]:
    """Row and column of the maximum; the first one in reading order on ties."""
    flat = int(np.argmax(np.asarray(heatmap)))
    row, col = divmod(flat, heatmap.shape[1])
    return row, col


def is_hit(heatmap: np.ndarray, region: np.ndarray, tolerance: int = 0) -> bool:
    """Whether the map's peak lies in ``region``, grown by ``tolerance`` pixels."""
    mask = np.asarray(region, dtype=bool)
    if mask.shape != heatmap.shape:
        raise ValueError(f"region {mask.shape} does not match the heatmap {heatmap.shape}")
    if tolerance < 0:
        raise ValueError("tolerance cannot be negative")
    if tolerance:
        mask = binary_dilation(mask, iterations=tolerance)
    row, col = peak(heatmap)
    return bool(mask[row, col])


def pointing_game(
    pairs: Iterable[tuple[np.ndarray, np.ndarray | None]], tolerance: int = 0
) -> PointingResult:
    """Score ``(heatmap, region)`` pairs; a ``None`` region is skipped, not missed."""
    hits = misses = skipped = 0
    for heatmap, region in pairs:
        if region is None:
            skipped += 1
        elif is_hit(heatmap, region, tolerance):
            hits += 1
        else:
            misses += 1
    return PointingResult(hits, misses, skipped, tolerance)
