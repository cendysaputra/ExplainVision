import numpy as np
from PIL import Image

from explainvision.config import ExplainConfig
from explainvision.figures import (
    comparison_figure,
    curves_figure,
    randomization_figure,
    save_figure,
)
from explainvision.pipeline import explain_image
from helpers import tiny_loaded


def test_comparison_figure_saves_a_png(tmp_path):
    image = Image.fromarray(np.zeros((16, 16, 3), dtype=np.uint8))
    cfg = ExplainConfig.from_dict({"methods": ["gradcam", "saliency"]})
    report = explain_image(tiny_loaded(), image, cfg=cfg, k=3)
    fig = comparison_figure(report)
    assert len(fig.axes) == 6
    path = save_figure(fig, tmp_path / "sub" / "cmp.png")
    assert path.stat().st_size > 1000
    assert Image.open(path).format == "PNG"


def test_title_mentions_a_class_that_is_not_top_1():
    image = Image.fromarray(np.zeros((16, 16, 3), dtype=np.uint8))
    cfg = ExplainConfig.from_dict({"methods": ["saliency"]})
    loaded = tiny_loaded()
    report = explain_image(loaded, image, cfg=cfg, k=3)
    other = next(p.index for p in report.predictions if p.index != report.class_index)
    report = explain_image(loaded, image, cfg=cfg, k=3, class_index=other)
    fig = comparison_figure(report)
    assert "top-1 is" in fig._suptitle.get_text()


def test_curves_figure_puts_the_area_in_the_legend(tmp_path):
    from explainvision.metrics.deletion import Curve

    x = np.linspace(0, 1, 5)
    pair = (Curve("deletion", x, 1 - x), Curve("insertion", x, x))
    fig = curves_figure({"gradcam": pair}, title="img0")
    texts = [t.get_text() for t in fig.axes[0].get_legend().get_texts()]
    assert texts == ["Grad-CAM (0.500)"]
    assert save_figure(fig, tmp_path / "curves.png").exists()


def test_randomization_figure_has_one_panel_per_stage(tmp_path):
    from explainvision.explainers import build_explainer
    from explainvision.metrics.randomization import randomization_test
    from helpers import tiny_batch, tiny_model

    model = tiny_model()
    batch = tiny_batch()
    result = randomization_test(
        model, batch, build_explainer("saliency"), 0, ["fc", "features.2", "features.0"]
    )
    picture = np.zeros((16, 16, 3), dtype=np.uint8)
    fig = randomization_figure(result, picture)
    assert len(fig.axes) == 4
    assert fig.axes[1].get_title().startswith("+ fc")
    assert save_figure(fig, tmp_path / "rand.png").exists()


def test_pointing_figure_marks_hits_and_misses(tmp_path):
    from explainvision.figures import pointing_figure

    region = np.zeros((8, 8), dtype=bool)
    region[:4, :4] = True
    inside = np.zeros((8, 8), dtype=np.float32)
    inside[1, 1] = 1.0
    outside = np.zeros((8, 8), dtype=np.float32)
    outside[6, 6] = 1.0
    fig = pointing_figure(
        np.zeros((8, 8, 3), dtype=np.uint8), region, {"gradcam": inside, "saliency": outside}
    )
    titles = [ax.get_title() for ax in fig.axes]
    assert titles == ["Grad-CAM\nhit", "Saliency\nmiss"]
    assert save_figure(fig, tmp_path / "pointing.png").is_file()


def test_agreement_figure_draws_both_matrices(tmp_path):
    from explainvision.figures import agreement_figure

    agreement = {
        "top_fraction": 0.1,
        "pairs": [
            {"methods": ["gradcam", "saliency"], "spearman_mean": 0.3, "top_iou_mean": 0.2},
            {"methods": ["gradcam", "gradcampp"], "spearman_mean": None, "top_iou_mean": 0.9},
            {"methods": ["saliency", "gradcampp"], "spearman_mean": -0.1, "top_iou_mean": 0.0},
        ],
    }
    fig = agreement_figure(agreement)
    assert [ax.get_title() for ax in fig.axes] == ["Spearman", "top 10% IoU"]
    texts = [t.get_text() for t in fig.axes[0].texts]
    assert "0.30" in texts and "n/a" in texts
    assert save_figure(fig, tmp_path / "agreement.png").is_file()


def test_class_figure_has_a_panel_per_class(tmp_path):
    from explainvision.explainers import build_explainer
    from explainvision.figures import class_figure
    from explainvision.pipeline import explain_classes

    image = Image.fromarray(np.random.default_rng(2).integers(0, 255, (20, 20, 3), np.uint8))
    reports = explain_classes(tiny_loaded(), image, build_explainer("gradcam"), top=3)
    fig = class_figure(reports, "gradcam")
    assert len(fig.axes) == 4
    assert fig.axes[1].get_title().startswith(reports[0].class_label)
    assert save_figure(fig, tmp_path / "classes.png").is_file()


def test_highlight_without_a_fraction_is_the_plain_overlay():
    from explainvision.figures import highlight
    from explainvision.utils.overlay import overlay

    image = np.full((8, 8, 3), 100, dtype=np.uint8)
    heat = np.linspace(0, 1, 64).reshape(8, 8)
    assert np.array_equal(highlight(image, heat, 0.5), overlay(image, heat, 0.5))


def test_highlight_outlines_the_top_of_the_map_in_white():
    from explainvision.figures import highlight

    image = np.zeros((8, 8, 3), dtype=np.uint8)
    heat = np.zeros((8, 8))
    heat[2:6, 2:6] = 1.0
    drawn = highlight(image, heat, alpha=0.0, outline_top=0.25)
    assert drawn[2, 2].tolist() == [255, 255, 255]
    assert drawn[4, 4].tolist() == [0, 0, 0]
    assert drawn[0, 0].tolist() == [0, 0, 0]


def test_comparison_and_class_figures_accept_an_outline():
    from explainvision.explainers import build_explainer
    from explainvision.figures import class_figure
    from explainvision.pipeline import explain_classes

    image = Image.fromarray(np.random.default_rng(3).integers(0, 255, (20, 20, 3), np.uint8))
    cfg = ExplainConfig.from_dict({"methods": ["gradcam"]})
    report = explain_image(tiny_loaded(), image, cfg=cfg, k=3)
    plain = comparison_figure(report).axes[3].images[0].get_array()
    outlined = comparison_figure(report, outline_top=0.2).axes[3].images[0].get_array()
    assert not np.array_equal(np.asarray(plain), np.asarray(outlined))
    reports = explain_classes(tiny_loaded(), image, build_explainer("gradcam"), top=2)
    assert len(class_figure(reports, "gradcam", outline_top=0.2).axes) == 3
