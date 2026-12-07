"""LIME and two SHAP variants through Captum. Off unless a config enables them.

They are slower and answer a different question from a class activation map
(PLAN.md, Perturbation methods and gradient methods), so the core path never
turns them on by itself.

Regions are a square grid of cells rather than superpixels. A grid needs no
segmentation library, is the same for every image, and its size is a config
field (``lime_grid``). GradientSHAP and KernelSHAP are separate estimators
and are reported under their own names, never as one "SHAP".
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from captum.attr import GradientShap, KernelShap, Lime
from torch import nn

from explainvision.explainers.attribution import make_baseline
from explainvision.explainers.base import Explainer


def grid_feature_mask(height: int, width: int, cells: int) -> torch.Tensor:
    """A ``(1, 1, H, W)`` mask that numbers a ``cells x cells`` grid row by row."""
    if cells < 1:
        raise ValueError("cells must be at least 1")
    rows = torch.clamp(torch.arange(height) * cells // height, max=cells - 1)
    cols = torch.clamp(torch.arange(width) * cells // width, max=cells - 1)
    return (rows[:, None] * cells + cols[None, :]).view(1, 1, height, width)


def _cell_weights(attribution: torch.Tensor, mask: torch.Tensor, cells: int) -> np.ndarray:
    """Collapse a per-pixel attribution, constant inside each cell, to the grid."""
    flat_mask = mask[0, 0].flatten()
    values = attribution[0, 0].flatten()
    grid = torch.zeros(cells * cells, dtype=values.dtype)
    grid[flat_mask] = values
    return grid.view(cells, cells).detach().cpu().numpy()


class _RegionExplainer(Explainer):
    kind = "surrogate"

    def __init__(self, samples: int = 500, grid: int = 8, seed: int = 0) -> None:
        if samples < 1:
            raise ValueError("samples must be at least 1")
        self.samples = samples
        self.grid = grid
        self.seed = seed

    def _attribute(
        self, model: nn.Module, batch: torch.Tensor, class_index: int, mask: torch.Tensor
    ) -> torch.Tensor:
        raise NotImplementedError

    def _explain(
        self, model: nn.Module, batch: torch.Tensor, class_index: int, layer: str | None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        mask = grid_feature_mask(batch.shape[2], batch.shape[3], self.grid).to(batch.device)
        torch.manual_seed(self.seed)
        with torch.no_grad():
            attribution = self._attribute(model, batch, class_index, mask)
        weights = _cell_weights(attribution, mask, self.grid)
        notes = {
            "samples": self.samples,
            "grid": self.grid,
            "seed": self.seed,
            "baseline": "zeros",
            "regions": f"{self.grid}x{self.grid} square cells",
            "positive_only": True,
            "negative_weight_total": float(np.minimum(weights, 0).sum()),
        }
        return np.maximum(weights, 0), notes


class LimeExplainer(_RegionExplainer):
    """LIME (Ribeiro, Singh and Guestrin, 2016) over grid cells."""

    name = "lime"

    def _attribute(
        self, model: nn.Module, batch: torch.Tensor, class_index: int, mask: torch.Tensor
    ) -> torch.Tensor:
        return Lime(model).attribute(
            batch,
            baselines=torch.zeros_like(batch),
            target=class_index,
            feature_mask=mask.expand_as(batch),
            n_samples=self.samples,
            perturbations_per_eval=min(32, self.samples),
        )


class KernelShapExplainer(_RegionExplainer):
    """KernelSHAP (Lundberg and Lee, 2017) over grid cells."""

    name = "kernel_shap"

    def _attribute(
        self, model: nn.Module, batch: torch.Tensor, class_index: int, mask: torch.Tensor
    ) -> torch.Tensor:
        return KernelShap(model).attribute(
            batch,
            baselines=torch.zeros_like(batch),
            target=class_index,
            feature_mask=mask.expand_as(batch),
            n_samples=self.samples,
            perturbations_per_eval=min(32, self.samples),
        )


class GradientShapExplainer(Explainer):
    """GradientSHAP (Lundberg and Lee, 2017; Captum's estimator).

    Expected gradients over a small baseline distribution: the zero image and
    a blurred copy of the input, with Gaussian noise on the samples.
    """

    name = "gradient_shap"
    kind = "attribution"

    def __init__(self, samples: int = 50, seed: int = 0, stdevs: float = 0.09) -> None:
        if samples < 1:
            raise ValueError("samples must be at least 1")
        self.samples = samples
        self.seed = seed
        self.stdevs = stdevs

    def _explain(
        self, model: nn.Module, batch: torch.Tensor, class_index: int, layer: str | None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        baselines = torch.cat([torch.zeros_like(batch), make_baseline(batch, "blur")])
        torch.manual_seed(self.seed)
        inputs = batch.clone().requires_grad_(True)
        attributions = GradientShap(model).attribute(
            inputs,
            baselines=baselines,
            target=class_index,
            n_samples=self.samples,
            stdevs=self.stdevs,
        )
        raw = attributions[0].detach().sum(dim=0).abs().cpu().numpy()
        notes = {
            "samples": self.samples,
            "seed": self.seed,
            "stdevs": self.stdevs,
            "baselines": ["zeros", "blur"],
            "aggregation": "abs of channel sum",
            "score": "logit",
        }
        return raw, notes
