"""One interface for every explanation method.

An explainer takes a model, a preprocessed ``(1, 3, H, W)`` batch, the
index of the class to explain and, for class activation maps, the name of
the target layer. It returns an :class:`Explanation`: a heatmap the size of
the model input, and the raw map at its native resolution.
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, ClassVar

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

#: What a heatmap is a map *of*. The UI and the write-up keep these apart.
KINDS = {
    "cam": "class activation map on the target-layer grid",
    "attribution": "input attribution, one value per pixel",
    "surrogate": "local surrogate weights over image regions",
}


@dataclass
class Explanation:
    """The result of one method on one image, for one class."""

    method: str
    kind: str
    class_index: int
    #: ``(H, W)`` float32 in ``[0, 1]``, aligned with the model input.
    heatmap: np.ndarray
    #: The map before upsampling and normalization. For a CAM method this is
    #: the coarse target-layer grid, which the app shows next to the overlay.
    raw: np.ndarray
    target_layer: str | None = None
    seconds: float = 0.0
    notes: dict[str, Any] = field(default_factory=dict)

    @property
    def grid(self) -> tuple[int, int]:
        """The resolution of the raw map, such as ``(7, 7)`` for ResNet-50 layer4."""
        return int(self.raw.shape[0]), int(self.raw.shape[1])


def normalize(values: np.ndarray) -> np.ndarray:
    """Min-max scale to ``[0, 1]``; a constant map becomes all zeros."""
    values = np.asarray(values, dtype=np.float32)
    lo, hi = float(values.min()), float(values.max())
    if not np.isfinite(lo) or not np.isfinite(hi):
        raise ValueError("the map holds non-finite values")
    if hi - lo < 1e-12:
        return np.zeros_like(values, dtype=np.float32)
    return ((values - lo) / (hi - lo)).astype(np.float32)


def upsample(raw: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Bilinear resize of a 2-D map to ``size`` = ``(height, width)``."""
    tensor = torch.as_tensor(np.asarray(raw, dtype=np.float32))[None, None]
    if tuple(tensor.shape[-2:]) == tuple(size):
        return tensor[0, 0].numpy()
    out = F.interpolate(tensor, size=size, mode="bilinear", align_corners=False)
    return out[0, 0].numpy()


def check_batch(batch: torch.Tensor) -> None:
    if batch.ndim != 4 or batch.shape[0] != 1 or batch.shape[1] != 3:
        raise ValueError(f"expected a (1, 3, H, W) batch, got {tuple(batch.shape)}")


class Explainer(ABC):
    """Base class: subclasses implement :meth:`_explain`."""

    name: ClassVar[str]
    kind: ClassVar[str]
    #: Whether the method reads a convolutional target layer.
    uses_layer: ClassVar[bool] = False

    def explain(
        self,
        model: nn.Module,
        batch: torch.Tensor,
        class_index: int,
        layer: str | None = None,
    ) -> Explanation:
        check_batch(batch)
        if self.uses_layer and not layer:
            raise ValueError(f"{self.name} needs a target layer")
        model.eval()
        device = next(model.parameters()).device
        batch = batch.to(device)
        start = time.perf_counter()
        raw, notes = self._explain(model, batch, int(class_index), layer)
        seconds = time.perf_counter() - start
        raw = np.asarray(raw, dtype=np.float32)
        if raw.ndim != 2:
            raise ValueError(f"{self.name} produced a map of shape {raw.shape}, expected 2-D")
        size = (int(batch.shape[2]), int(batch.shape[3]))
        heatmap = normalize(upsample(raw, size))
        return Explanation(
            method=self.name,
            kind=self.kind,
            class_index=int(class_index),
            heatmap=heatmap,
            raw=raw,
            target_layer=layer if self.uses_layer else None,
            seconds=seconds,
            notes=notes,
        )

    @abstractmethod
    def _explain(
        self, model: nn.Module, batch: torch.Tensor, class_index: int, layer: str | None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Return the raw 2-D map and any notes worth recording with it."""
