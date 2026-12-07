import numpy as np
import pytest
from PIL import Image

from explainvision.config import ExplainConfig
from explainvision.pipeline import explain_image
from helpers import tiny_loaded

FAST = ExplainConfig.from_dict({"ig_steps": 4, "scorecam_batch_size": 4})


def _image():
    return Image.fromarray(np.random.default_rng(1).integers(0, 255, (40, 30, 3), dtype=np.uint8))


def test_report_explains_the_top_prediction_with_every_core_method():
    report = explain_image(tiny_loaded(), _image(), cfg=FAST, k=3)
    assert report.class_index == report.predictions[0].index
    assert report.class_label in {"cat", "dog", "bird"}
    assert set(report.explanations) == set(FAST.methods)
    assert report.errors == {}
    assert report.model_input.shape == (16, 16, 3)
    for explanation in report.explanations.values():
        assert explanation.heatmap.shape == (16, 16)
        assert explanation.class_index == report.class_index


def test_another_class_can_be_explained():
    report = explain_image(tiny_loaded(), _image(), cfg=FAST, class_index=2)
    assert report.class_label == "bird"


def test_class_index_out_of_range():
    with pytest.raises(ValueError, match="outside"):
        explain_image(tiny_loaded(), _image(), cfg=FAST, class_index=3)


def test_one_failing_method_does_not_hide_the_others():
    report = explain_image(tiny_loaded(), _image(), cfg=FAST, layer="fc")
    assert "gradcam" in report.errors and "no spatial grid" in report.errors["gradcam"]
    assert "saliency" in report.explanations
    assert "integrated_gradients" in report.explanations


def test_k_is_capped_by_the_label_set():
    assert len(explain_image(tiny_loaded(), _image(), cfg=FAST, k=10).predictions) == 3


def test_to_dict_is_json_ready_and_leaves_the_maps_out():
    import json

    report = explain_image(tiny_loaded(), _image(), cfg=FAST, k=2)
    summary = json.loads(json.dumps(report.to_dict()))
    assert summary["class_index"] == report.class_index
    assert len(summary["predictions"]) == 2
    assert set(summary["methods"]) == set(FAST.methods)
    for entry in summary["methods"].values():
        assert len(entry["grid"]) == 2
        assert "heatmap" not in entry
    assert summary["errors"] == {}


def test_save_maps_writes_heatmap_and_raw_per_method(tmp_path):
    from explainvision.pipeline import save_maps

    report = explain_image(tiny_loaded(), _image(), cfg=FAST)
    written = save_maps(report, tmp_path / "maps")
    assert len(written) == 2 * len(report.explanations)
    for name, explanation in report.explanations.items():
        heatmap = np.load(tmp_path / "maps" / f"{name}_heatmap.npy")
        raw = np.load(tmp_path / "maps" / f"{name}_raw.npy")
        assert heatmap.shape == explanation.heatmap.shape
        assert raw.shape == explanation.raw.shape


def test_explain_classes_gives_one_report_per_top_class():
    from explainvision.explainers import build_explainer
    from explainvision.pipeline import explain_classes

    reports = explain_classes(tiny_loaded(), _image(), build_explainer("gradcam"), top=3)
    assert len(reports) == 3
    assert [r.class_index for r in reports] == [p.index for p in reports[0].predictions]
    assert all(list(r.explanations) == ["gradcam"] for r in reports)
