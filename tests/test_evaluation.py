import numpy as np
import pytest
from PIL import Image

from explainvision.config import Config, EvalConfig, ExplainConfig
from explainvision.datasets import EvalImage
from explainvision.evaluation import run_evaluation, summarize
from explainvision.explainers import build_explainers
from explainvision.explainers.base import Explainer
from helpers import tiny_loaded


def _images(count=3, labels=(0, 1, None)):
    rng = np.random.default_rng(0)
    return [
        EvalImage(
            f"img{i}",
            Image.fromarray(rng.integers(0, 255, (20, 20, 3), dtype=np.uint8)),
            labels[i % len(labels)],
        )
        for i in range(count)
    ]


def _config(loaded, methods=("saliency", "gradcam")):
    return Config(
        model=loaded.config,
        explain=ExplainConfig(methods=tuple(methods)),
        eval=EvalConfig(num_images=3, steps=4, randomization_images=2, warmup=1),
    )


def test_run_evaluation_scores_every_image_and_method():
    loaded = tiny_loaded()
    cfg = _config(loaded)
    result = run_evaluation(loaded, build_explainers(cfg.explain), _images(), cfg)
    assert [r.image_id for r in result.images] == ["img0", "img1", "img2"]
    for record in result.images:
        for method in record.methods.values():
            assert method.error is None
            assert 0.0 <= method.deletion.auc <= 1.0
            assert len(method.insertion.probabilities) == 5
    assert all(len(v) == 2 for v in result.randomization.values())
    assert all(r.complete for r in result.runtime.values())


def test_summary_keeps_true_class_curves_apart():
    loaded = tiny_loaded()
    cfg = _config(loaded)
    result = run_evaluation(loaded, build_explainers(cfg.explain), _images(), cfg)
    summary = summarize(result, cfg)
    misclassified = sum(1 for r in result.images if r.misclassified)
    saliency = summary["methods"]["saliency"]
    assert saliency["complete"]
    assert saliency["predicted_class"]["images"] == 3
    low, high = saliency["predicted_class"]["deletion_auc_ci95"]
    assert low <= saliency["predicted_class"]["deletion_auc_mean"] <= high
    assert "bootstrap" in summary["intervals"]
    spread = saliency["concentration"]
    assert spread["images"] == 3
    assert 0.0 <= spread["gini_mean"] <= 1.0 and 0.0 <= spread["entropy_mean"] <= 1.0
    assert saliency["true_class_on_misclassified"]["images"] == misclassified
    assert len(saliency["randomization"]["per_stage"]) == 3
    assert summary["pointing_game"]["status"] == "not_run"
    assert summary["pointing_game"]["score"] is None
    assert summary["agreement_on_image_list"]["labeled_images"] == 2
    assert summary["incomplete_methods"] == []
    assert summary["deletion"]["fractions"].tolist() == [0.0, 0.25, 0.5, 0.75, 1.0]


class _Broken(Explainer):
    name = "broken"
    kind = "attribution"

    def _explain(self, model, batch, class_index, layer):
        raise RuntimeError("no map today")


def test_a_failing_method_is_recorded_and_marked_incomplete():
    loaded = tiny_loaded()
    cfg = _config(loaded, methods=("saliency",))
    explainers = {"saliency": build_explainers(cfg.explain)["saliency"], "broken": _Broken()}
    summary = summarize(run_evaluation(loaded, explainers, _images(), cfg), cfg)
    assert summary["incomplete_methods"] == ["broken"]
    assert "no map today" in summary["methods"]["broken"]["errors"]["img0"]
    assert summary["methods"]["broken"]["predicted_class"]["deletion_auc_mean"] is None


def test_empty_image_list_is_an_error():
    loaded = tiny_loaded()
    cfg = _config(loaded)
    with pytest.raises(ValueError):
        run_evaluation(loaded, build_explainers(cfg.explain), [], cfg)


def test_regions_turn_on_the_pointing_game():
    loaded = tiny_loaded()
    cfg = _config(loaded)
    whole = [(0, 0, 20, 20)]
    regions = {"img0": whole, "img2": whole}
    result = run_evaluation(loaded, build_explainers(cfg.explain), _images(), cfg, regions=regions)
    assert [r.has_region for r in result.images] == [True, False, True]
    summary = summarize(result, cfg)
    assert summary["pointing_game"]["status"] == "ran"
    assert summary["pointing_game"]["images_with_region"] == 2
    for name in ("saliency", "gradcam"):
        pointing = summary["methods"][name]["pointing_game"]
        # A region covering the whole image is always hit.
        assert pointing["hits"] == 2 and pointing["misses"] == 0
        assert pointing["images_without_region"] == 1
        assert pointing["score"] == 1.0


def test_summary_describes_how_much_the_methods_agree():
    loaded = tiny_loaded()
    cfg = _config(loaded, methods=("saliency", "gradcam", "gradcampp"))
    result = run_evaluation(loaded, build_explainers(cfg.explain), _images(), cfg)
    agreement = summarize(result, cfg)["method_agreement"]
    assert agreement["top_fraction"] == 0.1
    assert [row["methods"] for row in agreement["pairs"]] == [
        ["saliency", "gradcam"],
        ["saliency", "gradcampp"],
        ["gradcam", "gradcampp"],
    ]
    for row in agreement["pairs"]:
        assert row["images"] == 3
        assert 0.0 <= row["top_iou_mean"] <= 1.0


def test_paired_comparison_counts_wins_on_shared_images():
    loaded = tiny_loaded()
    cfg = _config(loaded)
    result = run_evaluation(loaded, build_explainers(cfg.explain), _images(), cfg)
    rows = summarize(result, cfg)["paired_comparison"]
    assert [row["methods"] for row in rows] == [["saliency", "gradcam"]]
    for key in ("deletion", "insertion"):
        counts = rows[0][key]
        assert counts["images"] == 3
        assert counts["first_better"] + counts["second_better"] + counts["ties"] == 3


def test_max_sensitivity_is_off_unless_the_config_names_images():
    loaded = tiny_loaded()
    cfg = _config(loaded)
    result = run_evaluation(loaded, build_explainers(cfg.explain), _images(), cfg)
    assert result.sensitivity == {}
    summary = summarize(result, cfg)
    assert all(m["max_sensitivity"] is None for m in summary["methods"].values())


def test_max_sensitivity_scores_the_first_images_for_every_method():
    from dataclasses import replace

    loaded = tiny_loaded()
    base = _config(loaded)
    cfg = replace(base, eval=replace(base.eval, sensitivity_images=2, sensitivity_samples=2))
    result = run_evaluation(loaded, build_explainers(cfg.explain), _images(), cfg)
    assert set(result.sensitivity) == {"saliency", "gradcam"}
    assert all(len(v) == 2 for v in result.sensitivity.values())
    summary = summarize(result, cfg)
    for method in summary["methods"].values():
        block = method["max_sensitivity"]
        assert block["images"] == 2
        assert block["samples"] == 2
        assert block["mean_max_change"] >= 0
        assert len(block["per_image"]) == 2
        assert "not more faithful" in block["direction"]
