import io

import numpy as np
import pytest
from PIL import Image

from explainvision.utils.image import ImageLoadError, load_image, to_array


def _encode(image: Image.Image, fmt: str) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format=fmt)
    return buffer.getvalue()


@pytest.mark.parametrize("fmt", ["PNG", "JPEG", "WEBP"])
def test_supported_formats_load_as_rgb(fmt):
    data = _encode(Image.new("RGB", (20, 10), (10, 200, 30)), fmt)
    image = load_image(data)
    assert image.mode == "RGB"
    assert image.size == (20, 10)


def test_unsupported_format_is_rejected():
    data = _encode(Image.new("RGB", (8, 8)), "BMP")
    with pytest.raises(ImageLoadError, match="unsupported"):
        load_image(data)


def test_garbage_bytes_are_rejected():
    with pytest.raises(ImageLoadError):
        load_image(b"not an image")


def test_transparent_png_is_composited_on_white():
    data = _encode(Image.new("RGBA", (4, 4), (0, 0, 0, 0)), "PNG")
    array = to_array(load_image(data))
    assert array.shape == (4, 4, 3)
    assert (array == 255).all()


def test_exif_orientation_is_applied():
    image = Image.new("RGB", (30, 10), (0, 0, 0))
    exif = image.getexif()
    exif[0x0112] = 6  # rotate 90 degrees clockwise when displayed
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", exif=exif)
    assert load_image(buffer.getvalue()).size == (10, 30)


def test_load_from_path(tmp_path):
    path = tmp_path / "x.png"
    Image.new("RGB", (5, 6)).save(path)
    assert to_array(load_image(path)).dtype == np.uint8
