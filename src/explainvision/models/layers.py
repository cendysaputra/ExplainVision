"""Finding the target layer by name, and checking it has a spatial grid."""

from __future__ import annotations

import torch
from torch import nn


class LayerError(ValueError):
    """A target-layer name does not resolve, or the layer has no spatial grid."""


def get_module(model: nn.Module, name: str) -> nn.Module:
    """Resolve a dotted module name such as ``layer4`` or ``features.8``."""
    modules = dict(model.named_modules())
    if name in modules and name != "":
        return modules[name]
    candidates = [n for n in modules if n and n.split(".")[0] == name.split(".")[0]]
    hint = f"; modules under that prefix include {', '.join(candidates[:8])}" if candidates else ""
    raise LayerError(f"the model has no module named {name!r}{hint}")


def layer_output_shape(model: nn.Module, name: str, batch: torch.Tensor) -> tuple[int, ...]:
    """Run one forward pass and report the output shape of the named module."""
    module = get_module(model, name)
    shapes: list[tuple[int, ...]] = []

    def hook(_module: nn.Module, _inputs: object, output: object) -> None:
        if isinstance(output, torch.Tensor):
            shapes.append(tuple(output.shape))

    handle = module.register_forward_hook(hook)
    try:
        with torch.no_grad():
            model(batch)
    finally:
        handle.remove()
    if not shapes:
        raise LayerError(f"module {name!r} did not run in the forward pass")
    return shapes[0]


def require_spatial_layer(model: nn.Module, name: str, batch: torch.Tensor) -> tuple[int, int]:
    """Check that a CAM method can read this layer; return its ``(height, width)`` grid.

    A class activation map is a weighted sum of feature maps, so the layer
    has to emit a 4-dimensional tensor (batch, channels, height, width). The
    classifier head has no grid, and a CAM method refuses it by name.
    """
    shape = layer_output_shape(model, name, batch)
    if len(shape) != 4:
        raise LayerError(
            f"layer {name!r} outputs shape {shape}, which has no spatial grid; "
            "class activation maps need a convolutional layer (batch, channels, height, width)"
        )
    return shape[2], shape[3]


def spatial_layer_names(model: nn.Module, batch: torch.Tensor) -> list[str]:
    """Names of modules whose output is a 4-dimensional feature map, in forward order."""
    found: list[str] = []
    handles = []
    for name, module in model.named_modules():
        if not name:
            continue

        def hook(_m: nn.Module, _i: object, output: object, name: str = name) -> None:
            if isinstance(output, torch.Tensor) and output.ndim == 4 and name not in found:
                found.append(name)

        handles.append(module.register_forward_hook(hook))
    try:
        with torch.no_grad():
            model(batch)
    finally:
        for handle in handles:
            handle.remove()
    return found
