import pytest
import torch

from explainvision.config import ConfigError, load_config
from explainvision.models.layers import require_spatial_layer
from explainvision.models.torchvision_models import load_torchvision_model, resolve_weights


@pytest.mark.parametrize("name", ["resnet50", "efficientnet", "mobilenet_v3", "convnext"])
def test_random_init_model_has_imagenet_labels_and_a_grid(name, configs_dir):
    cfg = load_config(configs_dir / f"{name}.yaml").model
    loaded = load_torchvision_model(cfg, pretrained=False)
    assert loaded.num_classes == 1000
    assert "random init" in loaded.checkpoint_id
    batch = torch.zeros(1, 3, 224, 224)
    with torch.no_grad():
        logits = loaded.model(batch)
    assert logits.shape == (1, 1000)
    assert torch.isfinite(logits).all()
    assert require_spatial_layer(loaded.model, cfg.target_layer, batch) == (7, 7)


def test_unknown_weights_name_is_a_config_error():
    with pytest.raises(ConfigError, match="no weights"):
        resolve_weights("ResNet50_Weights.NOPE")


@pytest.mark.parametrize("name", ["resnet50", "efficientnet", "mobilenet_v3", "convnext"])
def test_every_randomization_stage_names_a_module(name, configs_dir):
    from explainvision.models.layers import get_module

    cfg = load_config(configs_dir / f"{name}.yaml").model
    loaded = load_torchvision_model(cfg, pretrained=False)
    for stage in cfg.randomization_stages:
        get_module(loaded.model, stage)
