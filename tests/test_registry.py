import pytest

from explainvision.config import ALL_METHODS, CORE_METHODS, ExplainConfig
from explainvision.explainers import LABELS, build_explainer, build_explainers, is_optional
from helpers import tiny_batch, tiny_model


def test_every_method_has_a_label():
    assert set(LABELS) == set(ALL_METHODS)


@pytest.mark.parametrize("name", ALL_METHODS)
def test_every_method_builds_and_names_itself(name):
    assert build_explainer(name).name == name


def test_default_config_builds_the_core_five():
    built = build_explainers(ExplainConfig())
    assert tuple(built) == CORE_METHODS
    assert not any(is_optional(n) for n in built)


def test_settings_reach_the_explainers():
    cfg = ExplainConfig.from_dict({"ig_steps": 7, "ig_baseline": "blur", "scorecam_batch_size": 3})
    assert build_explainer("integrated_gradients", cfg).steps == 7
    assert build_explainer("integrated_gradients", cfg).baseline == "blur"
    assert build_explainer("scorecam", cfg).batch_size == 3


def test_unknown_method():
    with pytest.raises(ValueError, match="unknown method"):
        build_explainer("occlusion")


@pytest.mark.parametrize("name", CORE_METHODS)
def test_core_methods_run_on_the_tiny_model(name):
    cfg = ExplainConfig.from_dict({"ig_steps": 4, "scorecam_batch_size": 4})
    result = build_explainer(name, cfg).explain(tiny_model(), tiny_batch(), 0, "features.3")
    assert result.heatmap.shape == (16, 16)
    assert result.method == name


def test_extra_cams_are_listed_but_off_by_default():
    from explainvision.config import EXTRA_CAM_METHODS
    from explainvision.explainers import is_extra_cam

    assert set(EXTRA_CAM_METHODS).isdisjoint(ExplainConfig().methods)
    cfg = ExplainConfig.from_dict({"methods": ["gradcam", "layercam", "eigencam"]})
    built = build_explainers(cfg)
    assert list(built) == ["gradcam", "layercam", "eigencam"]
    assert all(is_extra_cam(n) for n in ("xgradcam", "hirescam", "layercam", "eigencam"))
    assert not is_extra_cam("gradcam") and not is_optional("layercam")
    assert all(built[n].uses_layer for n in built)
