"""Reading images the way the app and the evaluation scripts both need them."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

#: Formats the demo accepts for upload (PLAN.md, Streamlit app, Inputs).
SUPPORTED_FORMATS = ("PNG", "JPEG", "WEBP")
#: File name endings read from an image folder.
SUPPORTED_SUFFIXES = (".png", ".jpg", ".jpeg", ".webp")


class ImageLoadError(ValueError):
    """The file is not an image this project reads."""


def load_image(source: str | Path | bytes | io.BytesIO) -> Image.Image:
    """Open a PNG, JPEG or WEBP image as an 8-bit RGB PIL image.

    The EXIF orientation is applied, so a phone photo is upright, and alpha
    is composited on white, so a transparent PNG does not turn black.
    """
    if isinstance(source, bytes):
        source = io.BytesIO(source)
    try:
        opened = Image.open(source)
        opened.load()
    except (UnidentifiedImageError, OSError) as exc:
        raise ImageLoadError(f"could not read an image: {exc}") from exc
    if opened.format not in SUPPORTED_FORMATS:
        raise ImageLoadError(
            f"unsupported image format {opened.format!r}; use {', '.join(SUPPORTED_FORMATS)}"
        )
    image: Image.Image = ImageOps.exif_transpose(opened)
    if image.mode in ("RGBA", "LA") or (image.mode == "P" and "transparency" in image.info):
        rgba = image.convert("RGBA")
        background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        image = Image.alpha_composite(background, rgba)
    return image.convert("RGB")


def to_array(image: Image.Image) -> np.ndarray:
    """An RGB PIL image as a ``(H, W, 3)`` uint8 array."""
    return np.asarray(image.convert("RGB"), dtype=np.uint8)
