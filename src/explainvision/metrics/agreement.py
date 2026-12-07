"""How much two methods agree on the same image and class.

Two numbers per pair of maps:

- the Spearman rank correlation over all pixels, which compares the whole
  ordering, and
- the intersection over union of the top ``fraction`` of pixels of each map,
  which only asks whether both point at the same region.

Agreement is not correctness. Two methods can agree on a background patch the
model really uses, or both be wrong in the same way; this is a description
of the maps, read beside deletion and insertion, never instead of them.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from explainvision.metrics.randomization import spearman


def top_mask(heatmap: np.ndarray, fraction: float) -> np.ndarray:
    """The ``fraction`` of pixels with the highest values, ties broken by position."""
    if not 0.0 < fraction <= 1.0:
        raise ValueError("fraction must be in (0, 1]")
    values = np.asarray(heatmap, dtype=np.float64).ravel()
    count = max(1, int(round(fraction * values.size)))
    order = np.argsort(-values, kind="stable")[:count]
    mask = np.zeros(values.size, dtype=bool)
    mask[order] = True
    return mask.reshape(np.asarray(heatmap).shape)


def top_iou(a: np.ndarray, b: np.ndarray, fraction: float = 0.1) -> float:
    """Intersection over union of the two maps' top ``fraction`` of pixels."""
    if np.asarray(a).shape != np.asarray(b).shape:
        raise ValueError(f"maps of different sizes: {np.shape(a)} and {np.shape(b)}")
    x, y = top_mask(a, fraction), top_mask(b, fraction)
    union = np.logical_or(x, y).sum()
    return float(np.logical_and(x, y).sum() / union)


@dataclass(frozen=True)
class PairAgreement:
    first: str
    second: str
    spearman: float
    top_iou: float

    def to_dict(self) -> dict[str, object]:
        return {
            "methods": [self.first, self.second],
            "spearman": None if math.isnan(self.spearman) else self.spearman,
            "top_iou": self.top_iou,
        }


def pairwise_agreement(
    heatmaps: Mapping[str, np.ndarray], fraction: float = 0.1
) -> list[PairAgreement]:
    """Every pair of maps, in the order the mapping lists them."""
    return [
        PairAgreement(
            a, b, spearman(heatmaps[a], heatmaps[b]), top_iou(heatmaps[a], heatmaps[b], fraction)
        )
        for a, b in itertools.combinations(heatmaps, 2)
    ]
