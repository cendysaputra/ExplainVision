import pytest

from explainvision.models.layers import (
    LayerError,
    get_module,
    layer_output_shape,
    require_spatial_layer,
    spatial_layer_names,
)
from helpers import tiny_batch, tiny_model


def test_dotted_name_resolves():
    model = tiny_model()
    assert get_module(model, "features.2") is model.features[2]


def test_unknown_name_lists_nearby_modules():
    with pytest.raises(LayerError, match="features.0"):
        get_module(tiny_model(), "features.9")


def test_empty_name_is_not_the_whole_model():
    with pytest.raises(LayerError):
        get_module(tiny_model(), "")


def test_output_shape_of_a_conv_layer():
    assert layer_output_shape(tiny_model(), "features.3", tiny_batch()) == (1, 8, 16, 16)


def test_conv_layer_has_a_grid():
    assert require_spatial_layer(tiny_model(), "features.3", tiny_batch()) == (16, 16)


def test_linear_head_is_refused_by_name():
    with pytest.raises(LayerError, match="'fc'.*no spatial grid"):
        require_spatial_layer(tiny_model(), "fc", tiny_batch())


def test_spatial_layers_are_listed_in_forward_order():
    names = spatial_layer_names(tiny_model(), tiny_batch())
    assert names[:2] == ["features.0", "features.1"]
    assert "fc" not in names
