"""Small statistics for run summaries: bootstrap intervals and paired wins.

A mean over a few dozen images hides how much it would move with another
draw of images. The bootstrap interval says how much, without assuming the
AUCs are normally distributed. It is seeded, so a run can be repeated.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def bootstrap_ci(
    values: Sequence[float], *, level: float = 0.95, resamples: int = 2000, seed: int = 0
) -> tuple[float, float] | None:
    """Percentile bootstrap interval of the mean; ``None`` with fewer than two values."""
    data = np.asarray([v for v in values if v is not None and np.isfinite(v)], dtype=np.float64)
    if data.size < 2:
        return None
    if not 0.0 < level < 1.0:
        raise ValueError("level must be between 0 and 1")
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, data.size, size=(resamples, data.size))
    means = data[picks].mean(axis=1)
    tail = (1.0 - level) / 2.0
    low, high = np.quantile(means, [tail, 1.0 - tail])
    return float(low), float(high)


def paired_wins(first: Sequence[float], second: Sequence[float], *, lower_is_better: bool) -> dict:
    """How often the first method beats the second on the same images."""
    if len(first) != len(second):
        raise ValueError("paired values must cover the same images")
    a = np.asarray(first, dtype=np.float64)
    b = np.asarray(second, dtype=np.float64)
    better = a < b if lower_is_better else a > b
    worse = a > b if lower_is_better else a < b
    return {
        "images": int(a.size),
        "first_better": int(better.sum()),
        "second_better": int(worse.sum()),
        "ties": int(a.size - better.sum() - worse.sum()),
    }
