import json

import numpy as np
import pytest
from PIL import Image

from explainvision.regions import (
    RegionsError,
    align_mask,
    box_mask,
    load_regions,
    model_region,
)
from helpers import tiny_loaded


def _write(tmp_path, data):
    path = tmp_path / "regions.json"
    path.write_text(json.dumps(data))
    return path


def test_load_regions_reads_boxes_per_image(tmp_path):
    regions = load_regions(_write(tmp_path, {"a.png": [[0, 0, 4, 4]], "b.png": []}))
    assert regions == {"a.png": [(0, 0, 4, 4)], "b.png": []}


@pytest.mark.parametrize(
    "data, message",
    [
        ([1, 2], "must map"),
        ({"a": "box"}, "list of boxes"),
        ({"a": [[0, 0, 4]]}, r"\[x0, y0, x1, y1\]"),
        ({"a": [[4, 0, 4, 4]]}, "empty"),
        ({"a": [[0, 0, "x", 4]]}, "not a number"),
    ],
)
def test_bad_files_say_what_is_wrong(tmp_path, data, message):
    with pytest.raises(RegionsError, match=message):
        load_regions(_write(tmp_path, data))


def test_a_missing_file_is_named(tmp_path):
    with pytest.raises(RegionsError, match="does not exist"):
        load_regions(tmp_path / "nope.json")


def test_box_mask_clips_to_the_image_and_rejects_boxes_outside_it():
    mask = box_mask((10, 6), [(5, 2, 50, 50)])
    assert mask.shape == (6, 10)
    assert mask[2:, 5:].all() and mask.sum() == 4 * 5
    with pytest.raises(RegionsError, match="outside"):
        box_mask((10, 6), [(20, 0, 30, 3)])


def test_align_mask_follows_the_preprocessing():
    loaded = tiny_loaded()
    mask = box_mask((40, 40), [(0, 0, 20, 40)])
    aligned = align_mask(mask, loaded.preprocessor)
    assert aligned.shape == (16, 16)
    assert aligned[:, :7].all() and not aligned[:, 9:].any()


def test_model_region_is_none_without_boxes():
    loaded = tiny_loaded()
    image = Image.fromarray(np.zeros((20, 20, 3), dtype=np.uint8))
    assert model_region(image, [], loaded.preprocessor) is None
    assert model_region(image, [(0, 0, 10, 10)], loaded.preprocessor).any()
