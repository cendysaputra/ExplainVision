import json

import pytest

from explainvision.report import NotReportableError, load_metrics, results_table


def _metrics(reportable=True):
    method = {
        "predicted_class": {"deletion_auc_mean": 0.21234, "insertion_auc_mean": 0.6},
        "randomization": {
            "per_stage": [
                {"stage": "fc", "spearman_mean": 0.9},
                {"stage": "layer1", "spearman_mean": 0.05},
            ]
        },
        "runtime": {"median_seconds": 0.0412, "device": "cpu: x86_64"},
    }
    return {
        "run_id": "r1",
        "reportable": reportable,
        "not_reportable_because": [] if reportable else ["the git tree had uncommitted changes"],
        "model": {"name": "ResNet-50", "checkpoint_id": "W", "target_layer": "layer4"},
        "image_ids": ["a", "b"],
        "methods": {"gradcam": method, "saliency": method | {"randomization": {}}},
    }


def test_table_has_a_row_per_method_with_values_from_the_json():
    table = results_table(_metrics(), "eval/runs/r1")
    assert "[r1](eval/runs/r1)" in table
    assert "| Grad-CAM | 0.212 | 0.600 | 0.05 | 0.04 |" in table
    assert "| Saliency | 0.212 | 0.600 | n/a | 0.04 |" in table
    assert "cpu: x86_64" in table
    assert "DRAFT" not in table


def test_unreportable_runs_are_refused_unless_drafted():
    with pytest.raises(NotReportableError, match="uncommitted"):
        results_table(_metrics(False), "x")
    draft = results_table(_metrics(False), "x", allow_draft=True)
    assert draft.startswith("**DRAFT")


def test_load_metrics_reads_a_run_directory(tmp_path):
    (tmp_path / "metrics.json").write_text(json.dumps({"run_id": "r"}))
    assert load_metrics(tmp_path)["run_id"] == "r"
    with pytest.raises(FileNotFoundError):
        load_metrics(tmp_path / "nope")


def test_a_run_with_regions_gets_a_pointing_column():
    metrics = _metrics()
    metrics["pointing_game"] = {
        "status": "ran",
        "images_with_region": 2,
        "regions_file": "boxes.json",
        "tolerance_pixels": 0,
    }
    for method in metrics["methods"].values():
        method["pointing_game"] = {"score": 0.5, "hits": 1, "misses": 1}
    table = results_table(metrics, "eval/runs/r1")
    assert "Pointing game |" in table
    assert "| Grad-CAM | 0.212 | 0.600 | 0.05 | 0.04 | 0.50 (1/2) |" in table
    assert "`boxes.json`" in table


def test_without_regions_there_is_no_pointing_column():
    metrics = _metrics() | {"pointing_game": {"status": "not_run"}}
    assert "Pointing" not in results_table(metrics, "eval/runs/r1")


def test_agreement_table_lists_each_pair():
    from explainvision.report import agreement_table

    metrics = {
        "method_agreement": {
            "top_fraction": 0.1,
            "pairs": [
                {
                    "methods": ["gradcam", "saliency"],
                    "spearman_mean": 0.123,
                    "top_iou_mean": None,
                    "images": 4,
                }
            ],
        }
    }
    table = agreement_table(metrics)
    assert "| Grad-CAM / Saliency | 0.12 | n/a | 4 |" in table
    assert "top 10%" in table
    assert agreement_table({}) == ""


def test_intervals_are_shown_next_to_the_means_when_recorded():
    metrics = _metrics()
    metrics["methods"]["gradcam"] = metrics["methods"]["gradcam"] | {
        "predicted_class": {
            "deletion_auc_mean": 0.2,
            "insertion_auc_mean": 0.6,
            "deletion_auc_ci95": [0.15, 0.25],
            "insertion_auc_ci95": [0.55, 0.65],
        }
    }
    table = results_table(metrics, "eval/runs/r1")
    assert "| Grad-CAM | 0.200 [0.150, 0.250] | 0.600 [0.550, 0.650] |" in table
    assert "bootstrap interval" in table


def test_comparison_table_puts_runs_side_by_side():
    from explainvision.report import comparison_table

    a = _metrics()
    b = _metrics() | {"run_id": "r2", "model": {"name": "ConvNeXt"}}
    b["methods"] = {"gradcam": a["methods"]["gradcam"]}
    table = comparison_table({"eval/runs/r1": a, "eval/runs/r2": b})
    assert "[r1](eval/runs/r1) ResNet-50" in table and "[r2](eval/runs/r2) ConvNeXt" in table
    assert "| Grad-CAM | 0.212 / 0.600 | 0.212 / 0.600 |" in table
    assert "| Saliency | 0.212 / 0.600 | n/a / n/a |" in table


def test_comparison_refuses_unreportable_runs_unless_drafted():
    from explainvision.report import comparison_table

    runs = {"a": _metrics(reportable=False)}
    with pytest.raises(NotReportableError, match="r1"):
        comparison_table(runs)
    assert comparison_table(runs, allow_draft=True).startswith("**DRAFT")


def test_sensitivity_table_lists_each_scored_method_and_says_what_it_is_not():
    from explainvision.report import sensitivity_table

    block = {
        "images": 3,
        "radius": 0.02,
        "samples": 5,
        "mean_max_change": 0.25,
        "mean_max_change_ci95": [0.2, 0.3],
    }
    metrics = {
        "methods": {
            "gradcam": {"max_sensitivity": block},
            "saliency": {"max_sensitivity": None},
        }
    }
    table = sensitivity_table(metrics)
    assert "| Grad-CAM | 0.250 [0.200, 0.300] | 3 |" in table
    assert "Saliency" not in table
    assert "copied 5 times" in table
    assert "not a faithful one" in table


def test_sensitivity_table_is_empty_when_the_run_did_not_score_it():
    from explainvision.report import sensitivity_table

    assert sensitivity_table({}) == ""
    assert sensitivity_table({"methods": {"gradcam": {"max_sensitivity": None}}}) == ""
