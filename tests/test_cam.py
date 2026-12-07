import numpy as np
import pytest
import torch

from explainvision.explainers.cam import (
    GradCAMExplainer,
    GradCAMPlusPlusExplainer,
    ScoreCAMExplainer,
)
from explainvision.models.layers import LayerError
from helpers import BrightnessCNN, bright_square_batch, tiny_batch, tiny_model

CAMS = [GradCAMExplainer(), GradCAMPlusPlusExplainer(), ScoreCAMExplainer(batch_size=4)]


@pytest.mark.parametrize("explainer", CAMS, ids=lambda e: e.name)
def test_cam_shapes_and_range(explainer):
    result = explainer.explain(tiny_model(), tiny_batch(), class_index=1, layer="features.3")
    assert result.kind == "cam"
    assert result.heatmap.shape == (16, 16)
    assert result.grid == (16, 16)
    assert result.heatmap.min() >= 0.0 and result.heatmap.max() <= 1.0
    assert result.target_layer == "features.3"
    assert (result.raw >= 0).all()


@pytest.mark.parametrize("explainer", CAMS, ids=lambda e: e.name)
@pytest.mark.parametrize("side", ["left", "right"])
def test_cam_mass_lands_on_the_bright_square(explainer, side):
    batch = bright_square_batch(32, side=side)
    heatmap = explainer.explain(BrightnessCNN().eval(), batch, 0, layer="features.1").heatmap
    left, right = heatmap[:, :16].sum(), heatmap[:, 16:].sum()
    assert (left > right) if side == "left" else (right > left)


@pytest.mark.parametrize("explainer", CAMS, ids=lambda e: e.name)
def test_cam_refuses_a_layer_with_no_grid(explainer):
    with pytest.raises(LayerError, match="no spatial grid"):
        explainer.explain(tiny_model(), tiny_batch(), 0, layer="fc")


def test_cam_needs_a_layer():
    with pytest.raises(ValueError, match="target layer"):
        GradCAMExplainer().explain(tiny_model(), tiny_batch(), 0)


def test_cam_leaves_no_hooks_behind():
    model = tiny_model()
    GradCAMExplainer().explain(model, tiny_batch(), 0, layer="features.3")
    assert not any(m._forward_hooks for m in model.modules())


def test_coarse_grid_is_kept_for_a_strided_layer():
    model = torch.nn.Sequential(
        torch.nn.Conv2d(3, 4, 3, stride=4, padding=1),
        torch.nn.ReLU(),
        torch.nn.AdaptiveAvgPool2d(1),
        torch.nn.Flatten(),
        torch.nn.Linear(4, 2),
    ).eval()
    result = GradCAMExplainer().explain(model, tiny_batch(size=32), 0, layer="1")
    assert result.grid == (8, 8)
    assert result.heatmap.shape == (32, 32)


def test_scorecam_rejects_zero_batch_size():
    with pytest.raises(ValueError):
        ScoreCAMExplainer(batch_size=0)


def test_scorecam_prints_no_progress_bar(capsys):
    ScoreCAMExplainer(batch_size=2).explain(tiny_model(), tiny_batch(), 0, layer="features.3")
    captured = capsys.readouterr()
    assert "it/s" not in captured.err


def test_gradcam_is_deterministic():
    a = GradCAMExplainer().explain(tiny_model(), tiny_batch(), 2, layer="features.3")
    b = GradCAMExplainer().explain(tiny_model(), tiny_batch(), 2, layer="features.3")
    np.testing.assert_allclose(a.heatmap, b.heatmap)
