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


def test_model_labels_need_no_weights(configs_dir):
    from explainvision.models import model_labels

    imagenet = model_labels(load_config(configs_dir / "resnet50.yaml").model)
    assert len(imagenet) == 1000 and "tabby" in imagenet
    cifar = model_labels(load_config(configs_dir / "cifar10_cnn.yaml").model)
    assert cifar[3] == "cat" and len(cifar) == 10


def test_model_labels_match_a_loaded_model(configs_dir):
    from explainvision.models import model_labels

    cfg = load_config(configs_dir / "efficientnet.yaml").model
    assert model_labels(cfg) == load_model(cfg, pretrained=False).labels
