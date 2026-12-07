import numpy as np
import pytest
import torch

from explainvision.explainers.optional import (
    GradientShapExplainer,
    KernelShapExplainer,
    LimeExplainer,
    grid_feature_mask,
)
from helpers import BrightnessCNN, bright_square_batch, tiny_batch, tiny_model


def test_grid_mask_numbers_cells_row_by_row():
    mask = grid_feature_mask(4, 4, 2)
    assert mask.shape == (1, 1, 4, 4)
    assert mask[0, 0].tolist() == [[0, 0, 1, 1], [0, 0, 1, 1], [2, 2, 3, 3], [2, 2, 3, 3]]


def test_grid_mask_handles_uneven_sizes():
    mask = grid_feature_mask(10, 7, 3)
    assert int(mask.max()) == 8
    assert len(torch.unique(mask)) == 9


@pytest.mark.parametrize("cls", [LimeExplainer, KernelShapExplainer])
def test_region_methods_return_the_grid(cls):
    result = cls(samples=40, grid=4).explain(tiny_model(), tiny_batch(), 1)
    assert result.kind == "surrogate"
    assert result.grid == (4, 4)
    assert result.heatmap.shape == (16, 16)
    assert result.notes["seed"] == 0


@pytest.mark.parametrize("cls", [LimeExplainer, KernelShapExplainer])
def test_region_methods_repeat_with_the_same_seed(cls):
    a = cls(samples=30, grid=4, seed=3).explain(tiny_model(), tiny_batch(), 0)
    b = cls(samples=30, grid=4, seed=3).explain(tiny_model(), tiny_batch(), 0)
    np.testing.assert_allclose(a.raw, b.raw)


@pytest.mark.parametrize("cls", [LimeExplainer, KernelShapExplainer])
def test_region_methods_find_the_bright_cells(cls):
    batch = bright_square_batch(32, "left")
    result = cls(samples=200, grid=4).explain(BrightnessCNN(), batch, 0)
    assert result.raw[:, :2].sum() > result.raw[:, 2:].sum()


def test_gradient_shap_is_a_pixel_attribution():
    result = GradientShapExplainer(samples=8).explain(tiny_model(), tiny_batch(), 2)
    assert result.kind == "attribution"
    assert result.grid == (16, 16)
    assert result.notes["baselines"] == ["zeros", "blur"]


@pytest.mark.parametrize("cls", [LimeExplainer, KernelShapExplainer, GradientShapExplainer])
def test_samples_must_be_positive(cls):
    with pytest.raises(ValueError):
        cls(samples=0)
