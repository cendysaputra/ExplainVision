"""Input attributions through Captum: Integrated Gradients and saliency.

Both differentiate the class **logit** with respect to the input pixels.
Neither reads a target layer; the UI says so instead of pretending.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from captum.attr import IntegratedGradients, Saliency
from torch import nn

from explainvision.explainers.base import Explainer

IG_BASELINES = ("zeros", "blur")


def make_baseline(batch: torch.Tensor, kind: str, blur_sigma: float = 5.0) -> torch.Tensor:
    """The reference input Integrated Gradients integrates from.

    ``zeros`` is the zero tensor, which in a mean-subtracted input is the
    dataset-mean image. ``blur`` is a heavily blurred copy of the input.
    """
    if kind == "zeros":
        return torch.zeros_like(batch)
    if kind == "blur":
        radius = max(1, int(round(3 * blur_sigma)))
        coords = torch.arange(-radius, radius + 1, dtype=batch.dtype, device=batch.device)
        kernel_1d = torch.exp(-(coords**2) / (2 * blur_sigma**2))
        kernel_1d = kernel_1d / kernel_1d.sum()
        channels = batch.shape[1]
        horizontal = kernel_1d.view(1, 1, 1, -1).repeat(channels, 1, 1, 1)
        vertical = kernel_1d.view(1, 1, -1, 1).repeat(channels, 1, 1, 1)
        padded = F.pad(batch, (radius, radius, 0, 0), mode="replicate")
        out = F.conv2d(padded, horizontal, groups=channels)
        out = F.pad(out, (0, 0, radius, radius), mode="replicate")
        return F.conv2d(out, vertical, groups=channels)
    raise ValueError(f"unknown baseline {kind!r}; choose from {', '.join(IG_BASELINES)}")


class IntegratedGradientsExplainer(Explainer):
    """Integrated Gradients (Sundararajan et al., 2017).

    The pixel map is the absolute value of the attribution summed over the
    colour channels. The convergence delta (completeness gap) is recorded.
    """

    name = "integrated_gradients"
    kind = "attribution"

    def __init__(self, steps: int = 50, baseline: str = "zeros", internal_batch_size: int = 16):
        if steps < 1:
            raise ValueError("steps must be at least 1")
        if baseline not in IG_BASELINES:
            raise ValueError(f"unknown baseline {baseline!r}")
        self.steps = steps
        self.baseline = baseline
        self.internal_batch_size = internal_batch_size

    def _explain(
        self, model: nn.Module, batch: torch.Tensor, class_index: int, layer: str | None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        ig = IntegratedGradients(model)
        inputs = batch.clone().requires_grad_(True)
        baseline = make_baseline(batch, self.baseline)
        attributions, delta = ig.attribute(
            inputs,
            baselines=baseline,
            target=class_index,
            n_steps=self.steps,
            internal_batch_size=self.internal_batch_size,
            return_convergence_delta=True,
        )
        summed = attributions[0].detach().sum(dim=0)
        raw = summed.abs().cpu().numpy()
        notes = {
            "baseline": self.baseline,
            "steps": self.steps,
            "convergence_delta": float(delta.abs().max()),
            "aggregation": "abs of channel sum",
            "score": "logit",
        }
        return raw, notes


class SaliencyExplainer(Explainer):
    """Vanilla gradient saliency (Simonyan, Vedaldi and Zisserman, 2014).

    The pixel map is the largest absolute gradient over the colour channels.
    """

    name = "saliency"
    kind = "attribution"

    def _explain(
        self, model: nn.Module, batch: torch.Tensor, class_index: int, layer: str | None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        inputs = batch.clone().requires_grad_(True)
        grads = Saliency(model).attribute(inputs, target=class_index, abs=True)
        raw = grads[0].detach().amax(dim=0).cpu().numpy()
        return raw, {"aggregation": "max abs over channels", "score": "logit"}
