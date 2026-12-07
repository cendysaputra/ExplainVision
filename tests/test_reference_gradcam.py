import numpy as np
import pytest

from explainvision.explainers.cam import GradCAMExplainer
from explainvision.explainers.reference import reference_gradcam
from helpers import BrightnessCNN, bright_square_batch, tiny_batch, tiny_model


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("class_index", [0, 1, 2])
def test_library_gradcam_matches_the_reference(seed, class_index):
    model, batch = tiny_model(seed), tiny_batch(seed)
    library = GradCAMExplainer().explain(model, batch, class_index, layer="features.3").raw
    reference = reference_gradcam(model, batch, class_index, "features.3")
    np.testing.assert_allclose(library, reference, rtol=1e-4, atol=1e-6)


def test_reference_on_the_bright_square():
    cam = reference_gradcam(BrightnessCNN(), bright_square_batch(32, "left"), 0, "features.1")
    assert cam[:, :16].sum() > cam[:, 16:].sum()


def test_reference_cleans_up_its_hook():
    model = tiny_model()
    reference_gradcam(model, tiny_batch(), 0, "features.3")
    assert not any(m._forward_hooks for m in model.modules())
