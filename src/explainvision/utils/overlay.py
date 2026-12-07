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


def mask_edges(mask: np.ndarray, width: int = 1) -> np.ndarray:
    """Pixels of ``mask`` within ``width`` steps of a pixel outside it (4-neighbourhood).

    The image border does not count as outside, so a mask that touches the
    border is not outlined along it.
    """
    region = np.asarray(mask, dtype=bool)
    if region.ndim != 2:
        raise ValueError("mask_edges needs a 2-D mask")
    if width < 1:
        raise ValueError("width must be at least 1")
    inner = region.copy()
    for _ in range(width):
        padded = np.pad(inner, 1, mode="edge")
        inner = inner & padded[:-2, 1:-1] & padded[2:, 1:-1] & padded[1:-1, :-2] & padded[1:-1, 2:]
    return region & ~inner


def outline(
    image: np.ndarray,
    mask: np.ndarray,
    color: tuple[int, int, int] = (255, 255, 255),
    width: int = 1,
) -> np.ndarray:
    """Draw the edge of ``mask`` on a copy of an RGB image of the same height and width."""
    picture = np.asarray(image)
    if picture.ndim != 3 or picture.shape[2] != 3:
        raise ValueError("outline needs an (H, W, 3) RGB image")
    if picture.shape[:2] != np.asarray(mask).shape:
        raise ValueError(
            f"the mask is {np.asarray(mask).shape} but the image is {picture.shape[:2]}"
        )
    drawn = picture.astype(np.uint8, copy=True)
    drawn[mask_edges(mask, width)] = np.asarray(color, dtype=np.uint8)
    return drawn
