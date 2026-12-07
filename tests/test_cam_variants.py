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
