"""Ground-truth regions for the pointing game.

A regions file is JSON that maps an image id, as the evaluation names it, to
the boxes around the object of that image's class, in pixels of the original
image::

    {"cat.jpg": [[12, 30, 140, 200]], "dog.png": [[0, 0, 64, 64], [70, 10, 90, 40]]}

Each box is ``[x0, y0, x1, y1]`` with ``x1`` and ``y1`` exclusive. A box is
drawn into a mask of the original image, and that mask goes through the
model's own preprocessing, so it is resized and cropped exactly like the
image the heatmap is aligned with.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from PIL import Image

from explainvision.utils.preprocess import Preprocessor

Box = tuple[int, int, int, int]


class RegionsError(ValueError):
    """The regions file is missing, unreadable or describes an impossible box."""


def _box(value: object, image_id: str) -> Box:
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        raise RegionsError(f"{image_id}: a box is [x0, y0, x1, y1], got {value!r}")
    try:
        x0, y0, x1, y1 = (int(v) for v in value)
    except (TypeError, ValueError) as exc:
        raise RegionsError(f"{image_id}: box {value!r} has a value that is not a number") from exc
    if x1 <= x0 or y1 <= y0 or min(x0, y0) < 0:
        raise RegionsError(f"{image_id}: box {value!r} is empty or starts before 0")
    return x0, y0, x1, y1


def load_regions(path: str | Path) -> dict[str, list[Box]]:
    """Read a regions file; an image with an empty list has no region."""
    file = Path(path)
    if not file.is_file():
        raise RegionsError(f"regions file {file} does not exist")
    try:
        data = json.loads(file.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise RegionsError(f"{file} is not valid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise RegionsError(f"{file} must map image ids to lists of boxes")
    regions: dict[str, list[Box]] = {}
    for image_id, boxes in data.items():
        if not isinstance(boxes, list):
            raise RegionsError(f"{image_id}: expected a list of boxes")
        regions[str(image_id)] = [_box(b, str(image_id)) for b in boxes]
    return regions


def box_mask(size: tuple[int, int], boxes: Sequence[Box]) -> np.ndarray:
    """A boolean ``(height, width)`` mask for an image of ``size = (width, height)``.

    Boxes are clipped to the image; one entirely outside it is an error,
    because it says the file was written for another picture.
    """
    width, height = size
    mask = np.zeros((height, width), dtype=bool)
    for x0, y0, x1, y1 in boxes:
        if x0 >= width or y0 >= height:
            raise RegionsError(f"box {(x0, y0, x1, y1)} lies outside a {width}x{height} image")
        mask[y0 : min(y1, height), x0 : min(x1, width)] = True
    return mask


def align_mask(mask: np.ndarray, preprocessor: Preprocessor) -> np.ndarray:
    """The mask as the model sees it: resized and cropped like the input image."""
    pixels = np.where(np.asarray(mask, dtype=bool), 255, 0).astype(np.uint8)
    rgb = Image.fromarray(np.stack([pixels] * 3, axis=-1))
    shown = preprocessor.to_display(preprocessor(rgb))
    return np.asarray(shown[..., 0] >= 128)


def model_region(
    image: Image.Image, boxes: Sequence[Box], preprocessor: Preprocessor
) -> np.ndarray | None:
    """The aligned region of ``image`` for the pointing game, or ``None`` with no boxes."""
    if not boxes:
        return None
    return align_mask(box_mask(image.size, boxes), preprocessor)
