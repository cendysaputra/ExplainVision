import pytest
import torch

from explainvision.config import ConfigError, ModelConfig
from explainvision.models.base import CheckpointMissingError
from explainvision.models.cifar_cnn import (
    build_from_spec,
    import_class,
    load_cifar_cnn,
    sha256_of,
)
from explainvision.models.layers import require_spatial_layer

LABELS = [f"class{i}" for i in range(10)]
SPEC = {
    "blocks": [
        {"out": 8, "bn": True},
        {"out": 8, "bn": True, "pool": 2},
        {"out": 16, "pool": 2, "dropout": 0.1},
    ],
    "head": {"pooling": "flatten", "grid": 8, "hidden": [32], "dropout": 0.2},
}
PRE = {"size": 32, "mean": [0.5, 0.5, 0.5], "std": [0.25, 0.25, 0.25]}


def _cfg(**overrides):
    data = {
        "name": "test cnn",
        "family": "cifar10_cnn",
        "target_layer": "features.8",
        "architecture": SPEC,
        "preprocess": PRE,
        "labels": LABELS,
    }
    data.update(overrides)
    return ModelConfig.from_dict(data)


def test_spec_builds_features_and_classifier():
    net = build_from_spec(SPEC).eval()
    with torch.no_grad():
        out = net(torch.zeros(2, 3, 32, 32))
    assert out.shape == (2, 10)
    assert require_spatial_layer(net, "features.8", torch.zeros(1, 3, 32, 32)) == (16, 16)


def test_spec_with_average_pooling():
    net = build_from_spec({"blocks": [{"out": 4}], "head": {"pooling": "avg"}}).eval()
    assert net(torch.zeros(1, 3, 32, 32)).shape == (1, 10)


def test_spec_needs_blocks():
    with pytest.raises(ConfigError, match="blocks"):
        build_from_spec({"blocks": []})


def test_missing_checkpoint_says_what_to_set():
    with pytest.raises(CheckpointMissingError, match="model.checkpoint"):
        load_cifar_cnn(_cfg())


def test_checkpoint_round_trip(tmp_path):
    source = build_from_spec(SPEC)
    path = tmp_path / "cnn.pt"
    torch.save(source.state_dict(), path)
    loaded = load_cifar_cnn(_cfg(checkpoint=str(path), checkpoint_sha256=sha256_of(path)))
    for key, value in source.state_dict().items():
        assert torch.equal(loaded.model.state_dict()[key], value)
    assert loaded.checkpoint_id.startswith("cnn.pt @")
    assert loaded.preprocessor.input_size == (32, 32)


def test_wrapped_and_dataparallel_state_dicts_load(tmp_path):
    source = build_from_spec(SPEC)
    state = {f"module.{k}": v for k, v in source.state_dict().items()}
    path = tmp_path / "wrapped.pt"
    torch.save({"model_state_dict": state, "epoch": 3}, path)
    load_cifar_cnn(_cfg(checkpoint=str(path)))


def test_hash_mismatch_is_refused(tmp_path):
    path = tmp_path / "cnn.pt"
    torch.save(build_from_spec(SPEC).state_dict(), path)
    with pytest.raises(ConfigError, match="SHA-256"):
        load_cifar_cnn(_cfg(checkpoint=str(path), checkpoint_sha256="0" * 64))


def test_architecture_mismatch_fails_loudly(tmp_path):
    other = build_from_spec({"blocks": [{"out": 4}], "head": {"pooling": "avg"}})
    path = tmp_path / "other.pt"
    torch.save(other.state_dict(), path)
    with pytest.raises(ConfigError, match="do not match"):
        load_cifar_cnn(_cfg(checkpoint=str(path)))


def test_random_init_needs_no_checkpoint():
    loaded = load_cifar_cnn(_cfg(), pretrained=False)
    assert loaded.checkpoint_id == "random init"
    assert loaded.num_classes == 10


def test_import_path_loads_a_module_class():
    cls = import_class("helpers:TinyCNN")
    assert cls.__name__ == "TinyCNN"


@pytest.mark.parametrize("path", ["helpers.TinyCNN", "no_such_module:X", "helpers:tiny_model"])
def test_bad_import_paths_are_config_errors(path):
    with pytest.raises(ConfigError):
        import_class(path)
