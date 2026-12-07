"""Wall-clock time per image and method.

Batch size is one, on one device. The first ``warmup`` calls are made on the
first images of the list and thrown away, so cuDNN autotuning, lazy imports
and allocator growth do not land in the measurement. The timed loop then
covers the full image list. A method that did not finish every image is
marked incomplete, and an incomplete timing is not reportable.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from explainvision.explainers.base import Explainer


@dataclass(frozen=True)
class RuntimeResult:
    method: str
    device: str
    warmup: int
    images: int
    seconds: list[float]

    @property
    def complete(self) -> bool:
        return len(self.seconds) == self.images

    @property
    def median(self) -> float | None:
        return float(np.median(self.seconds)) if self.seconds else None

    @property
    def spread(self) -> dict[str, float] | None:
        """Interquartile range plus the extremes, in seconds."""
        if not self.seconds:
            return None
        values = np.asarray(self.seconds, dtype=np.float64)
        q1, q3 = np.percentile(values, [25, 75])
        return {
            "q1": float(q1),
            "q3": float(q3),
            "iqr": float(q3 - q1),
            "min": float(min(self.seconds)),
            "max": float(max(self.seconds)),
        }

    def to_dict(self) -> dict[str, object]:
        return {
            "method": self.method,
            "device": self.device,
            "warmup": self.warmup,
            "images": self.images,
            "complete": self.complete,
            "seconds": self.seconds,
            "median_seconds": self.median,
            "spread_seconds": self.spread,
        }


def time_method(
    explainer: Explainer,
    model: nn.Module,
    batches: Sequence[torch.Tensor],
    class_indices: Sequence[int],
    *,
    layer: str | None = None,
    warmup: int = 2,
    device: str = "cpu",
) -> RuntimeResult:
    """Time ``explainer`` on every batch; ``class_indices`` pairs with ``batches``."""
    if len(batches) != len(class_indices):
        raise ValueError("one class index is needed per image")
    if warmup < 0:
        raise ValueError("warmup cannot be negative")
    for i in range(min(warmup, len(batches))):
        explainer.explain(model, batches[i], class_indices[i], layer)
    seconds = []
    for batch, class_index in zip(batches, class_indices, strict=True):
        seconds.append(explainer.explain(model, batch, class_index, layer).seconds)
    return RuntimeResult(explainer.name, device, warmup, len(batches), seconds)
