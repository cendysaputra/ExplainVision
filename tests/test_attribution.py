import numpy as np
import pytest
import torch

from explainvision.explainers.attribution import (
    IntegratedGradientsExplainer,
    SaliencyExplainer,
    make_baseline,
)
from helpers import BrightnessCNN, bright_square_batch, tiny_batch, tiny_model


def test_saliency_is_the_gradient_of_the_logit():
    model, batch = tiny_model(), tiny_batch()
    result = SaliencyExplainer().explain(model, batch, class_index=2)
    inputs = batch.clone().requires_grad_(True)
    model(inputs)[0, 2].backward()
    expected = inputs.grad[0].abs().amax(dim=0).numpy()
    np.testing.assert_allclose(result.raw, expected, rtol=1e-5, atol=1e-7)
    assert result.notes["score"] == "logit"
    assert result.kind == "attribution"


def test_saliency_ignores_the_layer_argument():
    result = SaliencyExplainer().explain(tiny_model(), tiny_batch(), 0, layer="features.3")
    assert result.target_layer is None
    assert result.grid == (16, 16)


def test_integrated_gradients_is_complete():
    model, batch = tiny_model(), tiny_batch()
    result = IntegratedGradientsExplainer(steps=200).explain(model, batch, class_index=0)
    assert result.notes["convergence_delta"] < 1e-2
    assert result.notes["baseline"] == "zeros"
    assert result.heatmap.shape == (16, 16)


def test_integrated_gradients_finds_the_bright_square():
    batch = bright_square_batch(32, side="right")
    heatmap = IntegratedGradientsExplainer(steps=32).explain(BrightnessCNN(), batch, 0).heatmap
    assert heatmap[:, 16:].sum() > heatmap[:, :16].sum()


def test_blur_baseline_changes_the_map():
    model, batch = tiny_model(), tiny_batch()
    zeros = IntegratedGradientsExplainer(steps=16).explain(model, batch, 1)
    blur = IntegratedGradientsExplainer(steps=16, baseline="blur").explain(model, batch, 1)
    assert not np.allclose(zeros.raw, blur.raw)
    assert blur.notes["baseline"] == "blur"


def test_blur_baseline_keeps_shape_and_smooths():
    batch = tiny_batch(size=32)
    blurred = make_baseline(batch, "blur", blur_sigma=2.0)
    assert blurred.shape == batch.shape
    assert blurred.std() < batch.std()


def test_constant_input_is_unchanged_by_blur():
    batch = torch.full((1, 3, 8, 8), 0.3)
    torch.testing.assert_close(make_baseline(batch, "blur"), batch)


@pytest.mark.parametrize("kwargs", [{"steps": 0}, {"baseline": "noise"}])
def test_integrated_gradients_rejects_bad_settings(kwargs):
    with pytest.raises(ValueError):
        IntegratedGradientsExplainer(**kwargs)


def test_unknown_baseline_kind():
    with pytest.raises(ValueError, match="unknown baseline"):
        make_baseline(tiny_batch(), "noise")
