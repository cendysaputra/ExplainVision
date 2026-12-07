"""Max-sensitivity: how far a map moves under small input noise (Yeh et al., 2019).

The model input is perturbed ``samples`` times with uniform noise, the same
explainer recomputes the map for the same class each time, and the score is
the largest relative change,

    max_i ||Φ(x + δ_i) − Φ(x)||₂ / ||Φ(x)||₂,   δ_i ~ U(−r·s, r·s),

where ``s`` is the standard deviation of the model input and ``r`` the radius.
Scaling by ``s`` keeps the radius meaningful whatever normalization the
checkpoint uses. Maps are the normalized, image-sized heatmaps, so methods
with different raw units are compared on the same footing.

Lower is steadier. A steady map is not a faithful one: a method that ignores
the input entirely has a sensitivity of zero. Read it beside the deletion,
insertion and randomization results, never alone.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from explainvision.explainers.base import Explainer


@dataclass(frozen=True)
class SensitivityResult:
    """The worst and mean relative change over the noisy copies of one image."""

    method: str
    class_index: int
    radius: float
    samples: int
    seed: int
    max_change: float
    mean_change: float

    def to_dict(self) -> dict[str, float | int | str]:
        return {
            "method": self.method,
            "class_index": self.class_index,
            "radius": self.radius,
            "samples": self.samples,
            "seed": self.seed,
            "max_change": self.max_change,
            "mean_change": self.mean_change,
        }


def relative_change(reference: np.ndarray, other: np.ndarray) -> float:
    """``||other − reference|| / ||reference||``; the plain norm when the reference is zero."""
    a = np.asarray(reference, dtype=np.float64)
    b = np.asarray(other, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"maps of different sizes: {a.shape} and {b.shape}")
    diff = float(np.linalg.norm(b - a))
    norm = float(np.linalg.norm(a))
    return diff / norm if norm > 0 else diff


def noisy_copies(
    batch: torch.Tensor, radius: float, samples: int, seed: int = 0
) -> list[torch.Tensor]:
    """``samples`` copies of ``batch`` with uniform noise of half-width ``radius`` × its std."""
    if radius < 0:
        raise ValueError("radius must be zero or more")
    if samples < 1:
        raise ValueError("samples must be at least 1")
    scale = radius * float(batch.detach().float().std())
    generator = torch.Generator().manual_seed(seed)
    copies = []
    for _ in range(samples):
        noise = (torch.rand(batch.shape, generator=generator) * 2 - 1) * scale
        copies.append(batch + noise.to(device=batch.device, dtype=batch.dtype))
    return copies


def max_sensitivity(
    model: nn.Module,
    explainer: Explainer,
    batch: torch.Tensor,
    class_index: int,
    *,
    layer: str | None = None,
    radius: float = 0.02,
    samples: int = 5,
    seed: int = 0,
) -> SensitivityResult:
    """Score one explainer on one image; see the module docstring for the formula."""
    reference = explainer.explain(model, batch, class_index, layer).heatmap
    changes = [
        relative_change(reference, explainer.explain(model, noisy, class_index, layer).heatmap)
        for noisy in noisy_copies(batch, radius, samples, seed)
    ]
    return SensitivityResult(
        method=explainer.name,
        class_index=int(class_index),
        radius=float(radius),
        samples=int(samples),
        seed=int(seed),
        max_change=float(max(changes)),
        mean_change=float(np.mean(changes)),
    )
