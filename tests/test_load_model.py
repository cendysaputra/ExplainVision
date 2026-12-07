import pytest

from explainvision.config import load_config
from explainvision.models import CheckpointMissingError, load_model


def test_dispatch_to_torchvision(configs_dir):
    loaded = load_model(load_config(configs_dir / "resnet50.yaml").model, pretrained=False)
    assert loaded.labels[0] == "tench"


def test_dispatch_to_cifar_without_checkpoint(configs_dir):
    cfg = load_config(configs_dir / "cifar10_cnn.yaml").model
    with pytest.raises(CheckpointMissingError):
        load_model(cfg)
    assert load_model(cfg, pretrained=False).labels[3] == "cat"
