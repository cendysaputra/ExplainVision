"""A from-scratch Grad-CAM, used only to check the library on the same tensor.

PLAN.md keeps pytorch-grad-cam as the implementation the app uses. This
version follows the six steps of Selvaraju et al. (2017) literally, so a test
can compare the two maps and catch a wrapper that differentiates the wrong
score or reads the wrong layer.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from explainvision.models.layers import get_module


def reference_gradcam(
    model: nn.Module, batch: torch.Tensor, class_index: int, layer: str
) -> np.ndarray:
    """Grad-CAM on the target-layer grid, before upsampling or normalization."""
    module = get_module(model, layer)
    store: dict[str, torch.Tensor] = {}

    def forward_hook(_m: nn.Module, _i: object, output: torch.Tensor) -> None:
        store["activations"] = output
        output.register_hook(lambda grad: store.__setitem__("gradients", grad))

    handle = module.register_forward_hook(forward_hook)
    try:
        model.eval()
        model.zero_grad()
        with torch.enable_grad():
            # 1. forward, 2. the class logit y^c, 3. backward to the target layer
            logit = model(batch)[0, class_index]
            logit.backward()
    finally:
        handle.remove()
    activations = store["activations"][0].detach()  # (K, h, w)
    gradients = store["gradients"][0].detach()  # (K, h, w)
    # 4. alpha_k^c: the spatial mean of each channel's gradient
    alpha = gradients.mean(dim=(1, 2))
    # 5. ReLU of the weighted sum of feature maps
    cam = torch.relu((alpha[:, None, None] * activations).sum(dim=0))
    return cam.cpu().numpy()
