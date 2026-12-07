import pytest

from explainvision.config import ConfigError, ModelConfig, config_from_dict, load_config

TORCHVISION = {
    "name": "ResNet-50",
    "family": "torchvision",
    "constructor": "resnet50",
    "weights": "ResNet50_Weights.IMAGENET1K_V2",
    "target_layer": "layer4",
}


def test_torchvision_model_config_reads():
    cfg = ModelConfig.from_dict(TORCHVISION)
    assert cfg.constructor == "resnet50"
    assert cfg.score == "logit"
    assert cfg.randomization_stages == []


def test_score_must_be_the_logit():
    with pytest.raises(ConfigError, match="logit"):
        ModelConfig.from_dict({**TORCHVISION, "score": "softmax"})


def test_unknown_family_is_rejected():
    with pytest.raises(ConfigError, match="family"):
        ModelConfig.from_dict({**TORCHVISION, "family": "vit"})


def test_unknown_field_is_rejected():
    with pytest.raises(ConfigError, match="unknown field"):
        ModelConfig.from_dict({**TORCHVISION, "targetlayer": "layer4"})


def test_torchvision_needs_weights():
    data = dict(TORCHVISION)
    del data["weights"]
    with pytest.raises(ConfigError, match="model.weights"):
        ModelConfig.from_dict(data)


def test_cifar_needs_ten_labels():
    data = {
        "name": "cnn",
        "family": "cifar10_cnn",
        "target_layer": "features.3",
        "architecture": {"blocks": []},
        "preprocess": {"size": 32},
        "labels": ["a", "b"],
    }
    with pytest.raises(ConfigError, match="10 CIFAR-10"):
        ModelConfig.from_dict(data)


def test_config_from_dict_rejects_unknown_sections():
    with pytest.raises(ConfigError, match="unknown field"):
        config_from_dict({"model": TORCHVISION, "modle": {}})


def test_load_config_reports_missing_file(tmp_path):
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "missing.yaml")


def test_load_config_round_trip(tmp_path):
    path = tmp_path / "cfg.yaml"
    path.write_text(
        "model:\n"
        "  name: ResNet-50\n"
        "  family: torchvision\n"
        "  constructor: resnet50\n"
        "  weights: ResNet50_Weights.IMAGENET1K_V2\n"
        "  target_layer: layer4\n",
        encoding="utf-8",
    )
    cfg = load_config(path)
    assert cfg.source == str(path)
    assert cfg.to_dict()["model"]["target_layer"] == "layer4"


def test_explain_defaults_are_the_five_core_methods():
    from explainvision.config import CORE_METHODS, ExplainConfig

    cfg = ExplainConfig.from_dict(None)
    assert cfg.methods == CORE_METHODS
    assert "lime" not in cfg.methods
    assert cfg.colormap == "turbo"


def test_explain_rejects_unknown_method():
    from explainvision.config import ExplainConfig

    with pytest.raises(ConfigError, match="unknown method"):
        ExplainConfig.from_dict({"methods": ["gradcam", "occlusion"]})


def test_explain_rejects_duplicate_method():
    from explainvision.config import ExplainConfig

    with pytest.raises(ConfigError, match="twice"):
        ExplainConfig.from_dict({"methods": ["gradcam", "gradcam"]})


@pytest.mark.parametrize("field,value", [("ig_steps", 0), ("alpha", 1.5), ("ig_baseline", "noise")])
def test_explain_rejects_bad_values(field, value):
    from explainvision.config import ExplainConfig

    with pytest.raises(ConfigError, match=field):
        ExplainConfig.from_dict({field: value})


def test_full_config_carries_explain_section():
    cfg = config_from_dict({"model": TORCHVISION, "explain": {"methods": ["saliency"]}})
    assert cfg.explain.methods == ("saliency",)


def test_eval_defaults_follow_the_plan():
    from explainvision.config import EvalConfig

    cfg = EvalConfig.from_dict(None)
    assert cfg.steps == 20
    assert cfg.deletion_fill == "mean"
    assert cfg.insertion_blur_kernel % 2 == 1


def test_eval_folder_needs_a_directory():
    from explainvision.config import EvalConfig

    with pytest.raises(ConfigError, match="image_dir"):
        EvalConfig.from_dict({"images": "folder"})


@pytest.mark.parametrize(
    "field,value",
    [
        ("insertion_blur_kernel", 4),
        ("steps", 0),
        ("deletion_fill", "black"),
        ("warmup", -1),
        ("pointing_tolerance", -2),
        ("sensitivity_images", -1),
        ("sensitivity_radius", 0),
        ("sensitivity_samples", 0),
    ],
)
def test_eval_rejects_bad_values(field, value):
    from explainvision.config import EvalConfig

    with pytest.raises(ConfigError, match=field):
        EvalConfig.from_dict({field: value})


def test_eval_regions_are_off_unless_a_file_is_named():
    from explainvision.config import EvalConfig

    assert EvalConfig.from_dict(None).regions is None
    cfg = EvalConfig.from_dict({"regions": "data/boxes.json", "pointing_tolerance": 3})
    assert cfg.regions == "data/boxes.json" and cfg.pointing_tolerance == 3


def test_eval_max_sensitivity_is_off_by_default():
    from explainvision.config import EvalConfig

    default = EvalConfig.from_dict(None)
    assert default.sensitivity_images == 0
    cfg = EvalConfig.from_dict(
        {"sensitivity_images": 4, "sensitivity_radius": 0.05, "sensitivity_samples": 3}
    )
    assert (cfg.sensitivity_images, cfg.sensitivity_radius, cfg.sensitivity_samples) == (
        4,
        0.05,
        3,
    )
