import importlib.util
from pathlib import Path

import pytest

EVAL = Path(__file__).resolve().parents[1] / "eval"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, EVAL / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_run_explanations_needs_a_config():
    module = _load("run_explanations")
    with pytest.raises(SystemExit):
        module.build_parser().parse_args([])


def test_run_explanations_reports_a_missing_dataset_as_an_error(tmp_path, configs_dir, capsys):
    module = _load("run_explanations")
    code = module.main(
        [
            "--config",
            str(configs_dir / "resnet50.yaml"),
            "--runs-dir",
            str(tmp_path / "runs"),
            "--data-root",
            str(tmp_path / "empty"),
            "--num-images",
            "1",
            "--methods",
            "saliency",
        ]
    )
    assert code == 2
    assert "download_cifar10" in capsys.readouterr().err


def test_failure_manifest_refuses_a_model_without_ten_labels(configs_dir, capsys):
    module = _load("build_failure_manifest")
    assert module.main(["--config", str(configs_dir / "resnet50.yaml")]) == 2
    assert "10 labels" in capsys.readouterr().err


def test_failure_manifest_reports_a_missing_dataset(configs_dir, tmp_path, capsys):
    module = _load("build_failure_manifest")
    code = module.main(
        ["--config", str(configs_dir / "cifar10_cnn.yaml"), "--data-root", str(tmp_path)]
    )
    assert code == 2
    assert "download_cifar10" in capsys.readouterr().err


def test_summarize_run_refuses_a_draft_unless_asked(tmp_path, capsys):
    import json

    module = _load("summarize_run")
    (tmp_path / "metrics.json").write_text(
        json.dumps(
            {
                "run_id": "r",
                "reportable": False,
                "not_reportable_because": ["the run did not finish"],
                "methods": {},
            }
        )
    )
    assert module.main([str(tmp_path)]) == 2
    assert "did not finish" in capsys.readouterr().err
    assert module.main([str(tmp_path), "--draft"]) == 0
    assert capsys.readouterr().out.startswith("**DRAFT")


def test_compare_runs_reads_each_run_directory(tmp_path, capsys):
    import json

    module = _load("compare_runs")
    for name in ("a", "b"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "metrics.json").write_text(
            json.dumps(
                {
                    "run_id": name,
                    "reportable": True,
                    "model": {"name": f"model-{name}"},
                    "methods": {"saliency": {"predicted_class": {"deletion_auc_mean": 0.3}}},
                }
            )
        )
    assert module.main([str(tmp_path / "a"), str(tmp_path / "b")]) == 0
    out = capsys.readouterr().out
    assert "model-a" in out and "model-b" in out
    assert "| Saliency | 0.300 / n/a | 0.300 / n/a |" in out
    assert module.main([str(tmp_path / "missing")]) == 2


def test_summarize_run_prints_the_sensitivity_table_when_the_run_has_one(tmp_path, capsys):
    import json

    module = _load("summarize_run")
    block = {"images": 2, "radius": 0.02, "samples": 3, "mean_max_change": 0.4}
    (tmp_path / "metrics.json").write_text(
        json.dumps(
            {
                "run_id": "r",
                "reportable": True,
                "methods": {
                    "saliency": {
                        "predicted_class": {},
                        "max_sensitivity": block,
                    }
                },
            }
        )
    )
    assert module.main([str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "lower is steadier" in out
    assert "| Saliency | 0.400 | 2 |" in out
