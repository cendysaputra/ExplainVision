import pytest

from explainvision.explainers.cam import HiResCAMExplainer, XGradCAMExplainer
from explainvision.models.layers import LayerError
from helpers import BrightnessCNN, bright_square_batch, tiny_batch, tiny_model

VARIANTS = [XGradCAMExplainer(), HiResCAMExplainer()]


@pytest.mark.parametrize("explainer", VARIANTS, ids=lambda e: e.name)
def test_variant_shapes_and_range(explainer):
    result = explainer.explain(tiny_model(), tiny_batch(), class_index=1, layer="features.3")
    assert result.kind == "cam"
    assert result.heatmap.shape == (16, 16)
    assert result.heatmap.min() >= 0.0 and result.heatmap.max() <= 1.0
    assert (result.raw >= 0).all()


@pytest.mark.parametrize("explainer", VARIANTS, ids=lambda e: e.name)
@pytest.mark.parametrize("side", ["left", "right"])
def test_variant_mass_lands_on_the_bright_square(explainer, side):
    batch = bright_square_batch(32, side=side)
    heatmap = explainer.explain(BrightnessCNN().eval(), batch, 0, layer="features.1").heatmap
    left, right = heatmap[:, :16].sum(), heatmap[:, 16:].sum()
    assert (left > right) if side == "left" else (right > left)


@pytest.mark.parametrize("explainer", VARIANTS, ids=lambda e: e.name)
def test_variant_refuses_a_layer_with_no_grid(explainer):
    with pytest.raises(LayerError, match="no spatial grid"):
        explainer.explain(tiny_model(), tiny_batch(), 0, layer="fc")


def test_layercam_works_on_a_shallow_layer():
    from explainvision.explainers.cam import LayerCAMExplainer

    result = LayerCAMExplainer().explain(tiny_model(), tiny_batch(), 0, layer="features.1")
    assert result.grid == (16, 16)
    assert result.heatmap.max() <= 1.0


@pytest.mark.parametrize("side", ["left", "right"])
def test_layercam_mass_lands_on_the_bright_square(side):
    from explainvision.explainers.cam import LayerCAMExplainer

    batch = bright_square_batch(32, side=side)
    heatmap = LayerCAMExplainer().explain(BrightnessCNN().eval(), batch, 0, "features.1").heatmap
    left, right = heatmap[:, :16].sum(), heatmap[:, 16:].sum()
    assert (left > right) if side == "left" else (right > left)


def test_eigencam_is_the_same_for_every_class_and_says_so():
    import numpy as np

    from explainvision.explainers.cam import EigenCAMExplainer

    explainer = EigenCAMExplainer()
    a = explainer.explain(tiny_model(), tiny_batch(), 0, layer="features.3")
    b = explainer.explain(tiny_model(), tiny_batch(), 2, layer="features.3")
    np.testing.assert_allclose(a.raw, b.raw, rtol=1e-5, atol=1e-6)
    assert a.notes["class_specific"] is False
