"""One preprocessing path per checkpoint.

The app and the evaluation scripts both call :class:`Preprocessor`, so the
demo explains the same tensor the metrics scored. ImageNet models take the
weights enum's own ``transforms()``; the CIFAR-10 CNN takes the recipe its
checkpoint was trained with, from the model config.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from PIL import Image
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as F

Transform = Callable[[Image.Image], torch.Tensor]


@dataclass(frozen=True)
class Preprocessor:
    """Turns an RGB image into the normalized batch a model scores."""

    name: str
    transform: Transform
    mean: tuple[float, float, float]
    std: tuple[float, float, float]
    input_size: tuple[int, int]

    def __call__(self, image: Image.Image) -> torch.Tensor:
        """A ``(1, 3, H, W)`` float tensor."""
        tensor = self.transform(image.convert("RGB"))
        if tensor.ndim != 3 or tensor.shape[0] != 3:
            raise ValueError(f"{self.name} produced a tensor of shape {tuple(tensor.shape)}")
        return tensor.unsqueeze(0)

    def to_display(self, batch: torch.Tensor) -> np.ndarray:
        """Undo the normalization of one image: ``(H, W, 3)`` uint8.

        This is the image the network actually scores, after resizing and
        cropping, which is what the heatmaps are aligned with.
        """
        tensor = batch[0] if batch.ndim == 4 else batch
        mean = torch.tensor(self.mean, dtype=tensor.dtype).view(3, 1, 1)
        std = torch.tensor(self.std, dtype=tensor.dtype).view(3, 1, 1)
        pixels = (tensor.detach().cpu() * std + mean).clamp(0.0, 1.0)
        return (pixels.permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)


def _triple(values: Sequence[float], what: str) -> tuple[float, float, float]:
    if len(values) != 3:
        raise ValueError(f"{what} needs three values, one per RGB channel")
    a, b, c = (float(v) for v in values)
    return (a, b, c)


def from_torchvision_weights(weights: Any) -> Preprocessor:
    """Wrap ``weights.transforms()`` without retyping it."""
    transform = weights.transforms()
    crop = transform.crop_size
    size = crop[0] if isinstance(crop, (list, tuple)) else int(crop)
    return Preprocessor(
        name=f"{weights}.transforms()",
        transform=transform,
        mean=_triple(transform.mean, "mean"),
        std=_triple(transform.std, "std"),
        input_size=(size, size),
    )


def from_config(recipe: dict[str, Any], name: str = "config") -> Preprocessor:
    """Build the preprocessing for a checkpoint from its config recipe.

    ``size`` is the square input the network expects, ``mean`` and ``std``
    the per-channel normalization it was trained with. ``center_crop`` crops
    a non-square upload to a square before resizing, so it is not squashed.
    """
    size = int(recipe["size"])
    mean = _triple(recipe["mean"], "preprocess.mean")
    std = _triple(recipe["std"], "preprocess.std")
    center_crop = bool(recipe.get("center_crop", True))
    interpolation = InterpolationMode(recipe.get("interpolation", "bilinear"))

    def transform(image: Image.Image) -> torch.Tensor:
        if center_crop:
            side = min(image.size)
            image = F.center_crop(image, [side, side])
        image = F.resize(image, [size, size], interpolation=interpolation, antialias=True)
        tensor = F.to_tensor(image)
        return F.normalize(tensor, mean=list(mean), std=list(std))

    return Preprocessor(
        name=f"{name} preprocess ({size}x{size})",
        transform=transform,
        mean=mean,
        std=std,
        input_size=(size, size),
    )
