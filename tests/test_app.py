from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from explainvision.app_support import NO_CHECKPOINT, NO_MANIFEST  # noqa: E402

APP = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"


@pytest.fixture
def app():
    at = AppTest.from_file(str(APP), default_timeout=120)
    at.run()
    assert not at.exception, at.exception
    return at


def test_the_unpinned_cifar_model_is_selected_first(app):
    assert app.sidebar.selectbox[0].value == "VisionClassify CIFAR-10 CNN"


def test_no_checkpoint_shows_a_message_and_no_class_bars(app):
    infos = [i.value for i in app.info]
    assert NO_CHECKPOINT in infos
    assert not app.get("imgs")


def test_the_gallery_tab_explains_how_to_get_a_manifest(app):
    assert NO_MANIFEST in [i.value for i in app.info]


def test_the_footer_names_the_config_and_says_no_checkpoint(app):
    footer = next(c.value for c in app.caption if "checkpoint:" in c.value)
    assert "checkpoint: none loaded" in footer
    assert "config: configs/cifar10_cnn.yaml" in footer
    assert "target layer: features.19" in footer


def test_the_default_methods_are_the_core_five(app):
    assert app.sidebar.multiselect[0].value == [
        "gradcam",
        "gradcampp",
        "scorecam",
        "integrated_gradients",
        "saliency",
    ]


def _report_script(app_path, tests_dir):
    import importlib.util
    import sys

    import numpy as np
    from PIL import Image

    sys.path.insert(0, tests_dir)
    from explainvision.config import ExplainConfig
    from explainvision.pipeline import explain_image
    from helpers import tiny_loaded

    spec = importlib.util.spec_from_file_location("ev_app", app_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    image = Image.fromarray(np.full((24, 24, 3), 128, dtype=np.uint8))
    cfg = ExplainConfig.from_dict({"methods": ["gradcam", "saliency", "eigencam"]})
    report = explain_image(tiny_loaded(), image, cfg=cfg, k=3)
    module.show_report(report, image, "tiny 16px", "turbo", 0.5)
    module.show_downloads(
        report, image_name="cat.png", model_name="tiny", checkpoint="c", colormap="turbo", alpha=0.5
    )


def test_a_report_shows_inputs_bars_and_two_images_per_method():
    at = AppTest.from_function(
        _report_script, args=(str(APP), str(Path(__file__).parent)), default_timeout=120
    )
    at.run()
    assert not at.exception, at.exception
    captions = [c.value for c in at.caption]
    assert any("attributes the input pixels" in c for c in captions)
    assert any("same for every class" in c for c in captions)
    assert any(c.startswith("grid: ") and "score: logit" in c for c in captions)
    assert at.subheader[0].value.startswith("Explaining: ")
    markdown = " ".join(m.value for m in at.markdown)
    assert "Grad-CAM" in markdown and "Saliency" in markdown and "Eigen-CAM" in markdown
    assert at.expander[0].label == "How much do the methods agree?"
    assert len(at.table) == 1
    labels = [b.label for b in at.get("download_button")]
    assert labels == ["Download figure (PNG)", "Download summary (JSON)"]


@pytest.mark.pretrained
def test_resnet50_loads_with_its_layer_and_checkpoint_in_the_footer(app):
    app.sidebar.selectbox[0].set_value("ResNet-50 (ImageNet)").run()
    assert not app.exception, app.exception
    assert NO_CHECKPOINT not in [i.value for i in app.info]
    assert app.sidebar.selectbox[1].value == "layer4"
    assert "layer3" in app.sidebar.selectbox[1].options
    footer = next(c.value for c in app.caption if "checkpoint:" in c.value)
    assert "IMAGENET1K" in footer


def _class_script(app_path, tests_dir):
    import importlib.util
    import sys

    import numpy as np
    from PIL import Image

    sys.path.insert(0, tests_dir)
    from explainvision.explainers import build_explainer
    from helpers import tiny_loaded

    spec = importlib.util.spec_from_file_location("ev_app", app_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    image = Image.fromarray(np.full((24, 24, 3), 100, dtype=np.uint8))
    module.show_class_comparison(
        tiny_loaded(), image, build_explainer("gradcam"), "features.3", "turbo", 0.5
    )


def test_class_comparison_draws_a_figure_and_explains_it():
    at = AppTest.from_function(
        _class_script, args=(str(APP), str(Path(__file__).parent)), default_timeout=120
    )
    at.run()
    assert not at.exception, at.exception
    assert any("class-discriminative" in c.value for c in at.caption)


def test_the_outline_slider_appears_only_when_asked(app):
    sliders = [s.label for s in app.sidebar.slider]
    assert "Share of pixels to outline" not in sliders
    box = next(c for c in app.sidebar.checkbox if c.label == "Outline the top of each map")
    box.check().run()
    assert not app.exception, app.exception
    slider = next(s for s in app.sidebar.slider if s.label == "Share of pixels to outline")
    assert slider.value == pytest.approx(0.2)
