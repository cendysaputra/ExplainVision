import numpy as np
from PIL import Image

from explainvision.config import ExplainConfig
from explainvision.figures import comparison_figure, save_figure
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
