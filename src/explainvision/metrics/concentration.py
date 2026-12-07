"""How concentrated a heatmap is.

Three descriptions of one map, all on the normalized heatmap in ``[0, 1]``:

- the Gini coefficient of its values: 0 when every pixel is equal, close to 1
  when a single pixel holds everything;
- the normalized entropy of the map as a distribution: 1 for a flat map,
  lower for a peaked one;
- the share of the total mass in the top 10% of pixels.

A concentrated map is easier to read, not more correct. A saliency map can
be concentrated on edges the model ignores; deletion and insertion are the
check on that.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from explainvision.metrics.agreement import top_mask


@dataclass(frozen=True)
class Concentration:
    gini: float
    entropy: float
    top_mass: float

    def to_dict(self) -> dict[str, float]:
        return {"gini": self.gini, "entropy": self.entropy, "top10_mass": self.top_mass}


def gini(values: np.ndarray) -> float:
    """Gini coefficient of non-negative values; 0 for an all-zero map."""
    x = np.sort(np.asarray(values, dtype=np.float64).ravel())
    if np.any(x < 0):
        raise ValueError("the Gini coefficient needs non-negative values")
    total = x.sum()
    if total == 0:
        return 0.0
    n = x.size
    ranks = np.arange(1, n + 1)
    return float((2.0 * (ranks * x).sum()) / (n * total) - (n + 1) / n)


def normalized_entropy(values: np.ndarray) -> float:
    """Entropy of the map as a distribution, divided by its maximum; 1 for flat or empty."""
    x = np.asarray(values, dtype=np.float64).ravel()
    total = x.sum()
    if total <= 0 or x.size < 2:
        return 1.0
    p = x[x > 0] / total
    return float(-(p * np.log(p)).sum() / np.log(x.size))


def concentration(heatmap: np.ndarray, fraction: float = 0.1) -> Concentration:
    values = np.clip(np.asarray(heatmap, dtype=np.float64), 0.0, None)
    total = values.sum()
    top = float(values[top_mask(values, fraction)].sum() / total) if total > 0 else fraction
    return Concentration(gini(values), normalized_entropy(values), top)
