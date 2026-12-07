import numpy as np
import pytest
import torch

from explainvision.explainers.base import Explainer, Explanation, normalize, upsample
from helpers import tiny_batch, tiny_model


class Constant(Explainer):
    name = "constant"
    kind = "attribution"

    def _explain(self, model, batch, class_index, layer):
        grid = np.zeros((4, 4), dtype=np.float32)
        grid[0, 0] = 2.0
        return grid, {"class": class_index}


def test_normalize_scales_to_unit_range():
    out = normalize(np.array([[1.0, 3.0], [2.0, 5.0]]))
    assert out.min() == 0.0 and out.max() == 1.0


def test_normalize_constant_map_is_zero():
    assert not normalize(np.full((3, 3), 7.0)).any()


def test_normalize_rejects_nan():
    with pytest.raises(ValueError, match="non-finite"):
        normalize(np.array([[np.nan, 1.0]]))


def test_upsample_keeps_a_peak_in_its_corner():
    grid = np.zeros((2, 2), dtype=np.float32)
    grid[1, 1] = 1.0
    big = upsample(grid, (16, 16))
    assert big.shape == (16, 16)
    assert big[12:, 12:].mean() > big[:4, :4].mean()


def test_explain_returns_image_sized_heatmap_and_raw_grid():
    result = Constant().explain(tiny_model(), tiny_batch(), class_index=1)
    assert isinstance(result, Explanation)
    assert result.heatmap.shape == (16, 16)
    assert result.grid == (4, 4)
    assert result.heatmap.max() == pytest.approx(1.0)
    assert result.notes == {"class": 1}
    assert result.target_layer is None
    assert result.seconds >= 0


def test_explain_rejects_a_batch_of_two():
    with pytest.raises(ValueError, match=r"\(1, 3, H, W\)"):
        Constant().explain(tiny_model(), torch.zeros(2, 3, 16, 16), 0)
