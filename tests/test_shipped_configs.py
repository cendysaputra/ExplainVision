from pathlib import Path

import pytest

from explainvision.config import load_config

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


@pytest.mark.parametrize("path", sorted(CONFIGS.glob("*.yaml")), ids=lambda p: p.name)
def test_every_shipped_config_validates(path):
    cfg = load_config(path)
    assert cfg.model.score == "logit"
    assert cfg.model.target_layer


def test_cifar_config_target_layer_is_the_last_conv_grid():
    import torch

    from explainvision.models.cifar_cnn import build_network
    from explainvision.models.layers import get_module, require_spatial_layer

    cfg = load_config(CONFIGS / "cifar10_cnn.yaml").model
    net = build_network(cfg).eval()
    assert require_spatial_layer(net, cfg.target_layer, torch.zeros(1, 3, 32, 32)) == (8, 8)
    for stage in cfg.randomization_stages:
        get_module(net, stage)
