"""Turning heatmaps into pictures: colormaps, overlays and the raw grid."""

from __future__ import annotations

import numpy as np
from matplotlib import colormaps
from PIL import Image


def colorize(heatmap: np.ndarray, colormap: str = "turbo") -> np.ndarray:
    """A ``[0, 1]`` map as an ``(H, W, 3)`` uint8 RGB image."""
    values = np.clip(np.asarray(heatmap, dtype=np.float32), 0.0, 1.0)
    try:
        cmap = colormaps[colormap]
    except KeyError as exc:
        raise ValueError(f"matplotlib has no colormap named {colormap!r}") from exc
    rgba = cmap(values)
    return (rgba[..., :3] * 255.0).round().astype(np.uint8)


def overlay(
    image: np.ndarray, heatmap: np.ndarray, alpha: float = 0.5, colormap: str = "turbo"
) -> np.ndarray:
    """Blend a colorized heatmap over an RGB image of the same height and width."""
    image = np.asarray(image)
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("overlay needs an (H, W, 3) RGB image")
    if image.shape[:2] != heatmap.shape:
        raise ValueError(
            f"the heatmap is {heatmap.shape} but the image is {image.shape[:2]}; "
            "draw the overlay on the model input the heatmap was computed for"
        )
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be between 0 and 1")
    colored = colorize(heatmap, colormap).astype(np.float32)
    blended = (1.0 - alpha) * image.astype(np.float32) + alpha * colored
    return blended.round().clip(0, 255).astype(np.uint8)


def show_grid(raw: np.ndarray, size: tuple[int, int], colormap: str = "turbo") -> np.ndarray:
    """The raw map blown up with nearest-neighbour sampling, so each cell stays a block.

    A 7x7 Grad-CAM drawn this way looks like 49 squares, which is what it is.
    """
    raw = np.asarray(raw, dtype=np.float32)
    lo, hi = float(raw.min()), float(raw.max())
    scaled = (raw - lo) / (hi - lo) if hi - lo > 1e-12 else np.zeros_like(raw)
    picture = Image.fromarray(colorize(scaled, colormap))
    return np.asarray(picture.resize((size[1], size[0]), resample=Image.Resampling.NEAREST))
