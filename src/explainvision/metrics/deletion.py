"""Deletion and insertion curves (Petsiuk, Das and Saenko, 2018).

Pixels are ranked by the heatmap, most important first.

Deletion
    Start from the real image and replace pixels with the dataset mean (zero
    in the normalized tensor) in that order. Record the softmax probability
    of the explained class after each step. A **lower** area means the
    probability fell sooner.

Insertion
    Start from a Gaussian-blurred copy and write the original pixels back in
    the same order. A **higher** area is the matching direction.

The x-axis is the fraction of pixels changed, on ``steps + 1`` evenly spaced
points from 0 to 1, so the default ``steps = 20`` gives twenty intervals.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import torch
from torch import nn


@dataclass(frozen=True)
class Curve:
    """One deletion or insertion curve on one image."""

    kind: str
    fractions: np.ndarray
    probabilities: np.ndarray

    @property
    def auc(self) -> float:
        return area_under(self.fractions, self.probabilities)


def area_under(x: np.ndarray, y: np.ndarray) -> float:
    """Trapezoidal area; ``x`` runs from 0 to 1, so the area is in ``[0, 1]``."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.shape != y.shape or x.ndim != 1 or len(x) < 2:
        raise ValueError("area_under needs two 1-D arrays of the same length, at least 2")
    return float(np.sum((x[1:] - x[:-1]) * (y[1:] + y[:-1]) / 2.0))


def fraction_grid(steps: int) -> np.ndarray:
    if steps < 1:
        raise ValueError("steps must be at least 1")
    return np.linspace(0.0, 1.0, steps + 1)


def pixel_order(heatmap: np.ndarray) -> np.ndarray:
    """Flat pixel indices from most to least important; ties keep reading order."""
    flat = np.asarray(heatmap, dtype=np.float64).ravel()
    return np.argsort(-flat, kind="stable")


def gaussian_blur(batch: torch.Tensor, kernel: int, sigma: float) -> torch.Tensor:
    """Blur every channel of a ``(1, C, H, W)`` tensor with OpenCV."""
    if kernel < 1 or kernel % 2 == 0:
        raise ValueError("the blur kernel must be a positive odd number")
    image = batch[0].detach().cpu().permute(1, 2, 0).numpy().astype(np.float32)
    blurred = cv2.GaussianBlur(image, (kernel, kernel), sigma, borderType=cv2.BORDER_REFLECT)
    if blurred.ndim == 2:
        blurred = blurred[..., None]
    return torch.from_numpy(blurred).permute(2, 0, 1).unsqueeze(0).to(batch)


def _mix_series(
    start: torch.Tensor, end: torch.Tensor, order: np.ndarray, fractions: np.ndarray
) -> torch.Tensor:
    """Images that take pixels from ``end`` in ``order``, one per fraction."""
    _, channels, height, width = start.shape
    total = height * width
    frames = []
    for fraction in fractions:
        count = int(round(fraction * total))
        mask = torch.zeros(total, dtype=torch.bool)
        mask[torch.as_tensor(order[:count].copy(), dtype=torch.long)] = True
        mask_2d = mask.view(1, 1, height, width).to(start.device)
        frames.append(torch.where(mask_2d, end, start))
    return torch.cat(frames, dim=0)


def _probabilities(
    model: nn.Module, images: torch.Tensor, class_index: int, batch_size: int
) -> np.ndarray:
    values = []
    with torch.no_grad():
        for i in range(0, images.shape[0], batch_size):
            logits = model(images[i : i + batch_size])
            values.append(torch.softmax(logits, dim=1)[:, class_index].cpu())
    return torch.cat(values).numpy()


def _on_model_device(model: nn.Module, batch: torch.Tensor) -> torch.Tensor:
    return batch.to(next(model.parameters()).device)


def _check(batch: torch.Tensor, heatmap: np.ndarray) -> None:
    if batch.ndim != 4 or batch.shape[0] != 1:
        raise ValueError("expected a (1, C, H, W) batch")
    if tuple(heatmap.shape) != tuple(batch.shape[2:]):
        raise ValueError(
            f"heatmap shape {heatmap.shape} does not match the input {tuple(batch.shape[2:])}"
        )


def deletion_curve(
    model: nn.Module,
    batch: torch.Tensor,
    heatmap: np.ndarray,
    class_index: int,
    *,
    steps: int = 20,
    batch_size: int = 32,
) -> Curve:
    """Remove the most important pixels first, filling with the mean (zero)."""
    _check(batch, heatmap)
    batch = _on_model_device(model, batch)
    fractions = fraction_grid(steps)
    images = _mix_series(batch, torch.zeros_like(batch), pixel_order(heatmap), fractions)
    probs = _probabilities(model, images, class_index, batch_size)
    return Curve("deletion", fractions, probs)


def insertion_curve(
    model: nn.Module,
    batch: torch.Tensor,
    heatmap: np.ndarray,
    class_index: int,
    *,
    steps: int = 20,
    blur_kernel: int = 11,
    blur_sigma: float = 5.0,
    batch_size: int = 32,
) -> Curve:
    """Restore the most important pixels first, starting from a blurred copy."""
    _check(batch, heatmap)
    batch = _on_model_device(model, batch)
    fractions = fraction_grid(steps)
    blurred = gaussian_blur(batch, blur_kernel, blur_sigma)
    images = _mix_series(blurred, batch, pixel_order(heatmap), fractions)
    probs = _probabilities(model, images, class_index, batch_size)
    return Curve("insertion", fractions, probs)
