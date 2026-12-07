"""Class activation maps through pytorch-grad-cam (jacobgil).

The core three are Grad-CAM, Grad-CAM++ and Score-CAM. XGrad-CAM, HiResCAM,
LayerCAM and Eigen-CAM are extra variants, off unless a config lists them.

The library computes the maps. This module adds three things the plan asks
for: the target layer is checked for a spatial grid first, the class score
is the logit (``ClassifierOutputTarget`` indexes the raw model output), and
the coarse map on the target-layer grid is kept next to the upsampled one.
"""

from __future__ import annotations

from typing import Any, ClassVar
from unittest import mock

import numpy as np
import torch
from pytorch_grad_cam import (
    EigenCAM,
    GradCAM,
    GradCAMPlusPlus,
    HiResCAM,
    LayerCAM,
    ScoreCAM,
    XGradCAM,
)
from pytorch_grad_cam import score_cam as _score_cam_module
from pytorch_grad_cam.base_cam import BaseCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from torch import nn

from explainvision.explainers.base import Explainer
from explainvision.models.layers import get_module, require_spatial_layer


class _QuietTqdm:
    """Stand-in for the ``tqdm`` module inside Score-CAM: no progress bars."""

    @staticmethod
    def tqdm(iterable: Any, *args: Any, **kwargs: Any) -> Any:
        return iterable


def _capturing(cam_class: type[BaseCAM]) -> type[BaseCAM]:
    """A subclass that remembers the weighted sum before scaling."""

    class Capturing(cam_class):
        raw_maps: list[np.ndarray]

        def get_cam_image(self, *args: Any, **kwargs: Any) -> np.ndarray:
            cam = super().get_cam_image(*args, **kwargs)
            # ReLU once, on the weighted sum (Selvaraju et al., 2017, eq. 2).
            self.raw_maps.append(np.maximum(np.asarray(cam), 0))
            return cam

    Capturing.__name__ = f"Capturing{cam_class.__name__}"
    return Capturing


class CAMExplainer(Explainer):
    """Shared code for the three pytorch-grad-cam methods."""

    kind = "cam"
    uses_layer = True
    cam_class: ClassVar[type[BaseCAM]]

    def _build(self, model: nn.Module, module: nn.Module) -> BaseCAM:
        cam = _capturing(self.cam_class)(model=model, target_layers=[module])
        cam.raw_maps = []
        return cam

    def _explain(
        self, model: nn.Module, batch: torch.Tensor, class_index: int, layer: str | None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        assert layer is not None
        grid = require_spatial_layer(model, layer, batch)
        module = get_module(model, layer)
        cam = self._build(model, module)
        try:
            with torch.enable_grad():
                cam(input_tensor=batch, targets=[ClassifierOutputTarget(class_index)])
        finally:
            cam.activations_and_grads.release()
        raw = cam.raw_maps[-1][0]
        if raw.shape != grid:
            raise RuntimeError(f"expected a {grid} map from {layer!r}, got {raw.shape}")
        return raw, {"grid": list(grid), "score": "logit"}


class GradCAMExplainer(CAMExplainer):
    """Grad-CAM (Selvaraju et al., 2017): gradient-averaged channel weights."""

    name = "gradcam"
    cam_class = GradCAM


class GradCAMPlusPlusExplainer(CAMExplainer):
    """Grad-CAM++ (Chattopadhay et al., 2018): higher-order gradient weights."""

    name = "gradcampp"
    cam_class = GradCAMPlusPlus


class ScoreCAMExplainer(CAMExplainer):
    """Score-CAM (Wang et al., 2020): one masked forward pass per channel, no gradient."""

    name = "scorecam"
    cam_class = ScoreCAM

    def __init__(self, batch_size: int = 32) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        self.batch_size = batch_size

    def _build(self, model: nn.Module, module: nn.Module) -> BaseCAM:
        cam = super()._build(model, module)
        cam.batch_size = self.batch_size
        return cam

    def _explain(
        self, model: nn.Module, batch: torch.Tensor, class_index: int, layer: str | None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        with mock.patch.object(_score_cam_module, "tqdm", _QuietTqdm):
            raw, notes = super()._explain(model, batch, class_index, layer)
        notes["batch_size"] = self.batch_size
        notes["mask"] = "upsampled activation map, min-max normalized, times the input"
        return raw, notes


class XGradCAMExplainer(CAMExplainer):
    """XGrad-CAM (Fu et al., 2020): gradients weighted by the normalized activations."""

    name = "xgradcam"
    cam_class = XGradCAM


class HiResCAMExplainer(CAMExplainer):
    """HiResCAM (Draelos and Carin, 2020): element-wise gradient times activation.

    Unlike Grad-CAM it does not average the gradient over the grid first, so a
    location only lights up where the class score actually depends on it.
    """

    name = "hirescam"
    cam_class = HiResCAM


class LayerCAMExplainer(CAMExplainer):
    """LayerCAM (Jiang et al., 2021): positive gradients weight each location separately.

    It is meant to work on shallower layers too, where the spatial grid is
    finer than the last convolutional block.
    """

    name = "layercam"
    cam_class = LayerCAM


class EigenCAMExplainer(CAMExplainer):
    """Eigen-CAM (Muhammad and Yeasin, 2020): first principal component of the activations.

    It uses no gradient and no class score, so the map is the same for every
    class. The notes say so, and a figure should not present it as an
    explanation of one class.
    """

    name = "eigencam"
    cam_class = EigenCAM

    def _explain(
        self, model: nn.Module, batch: torch.Tensor, class_index: int, layer: str | None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        raw, notes = super()._explain(model, batch, class_index, layer)
        notes["class_specific"] = False
        notes["score"] = "none: principal component of the activations"
        return raw, notes
