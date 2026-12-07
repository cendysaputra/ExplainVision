import json
import subprocess

import numpy as np
import pytest
import yaml
from PIL import Image

from explainvision.datasets import EvalImage
from explainvision.runner import Overrides, execute
from helpers import tiny_loaded

MODEL = {
    "name": "tiny",
    "family": "torchvision",
    "constructor": "resnet18",
    "weights": "ResNet18_Weights.IMAGENET1K_V1",
    "target_layer": "features.3",
    "randomization_stages": ["fc", "features.2", "features.0"],
}


@pytest.fixture
def config_file(tmp_path):
    path = tmp_path / "tiny.yaml"
    data = {
        "model": MODEL,
        "explain": {"methods": ["gradcam", "saliency", "integrated_gradients"], "ig_steps": 4},
        "eval": {
            "images": "folder",
            "image_dir": "unused",
            "num_images": 3,
            "steps": 4,
            "randomization_images": 2,
            "warmup": 1,
        },
    }
    path.write_text(yaml.safe_dump(data))
    return path


def _images():
    rng = np.random.default_rng(1)
    return [
        EvalImage(
            f"img{i}.png", Image.fromarray(rng.integers(0, 255, (20, 20, 3), np.uint8)), i % 3
        )
        for i in range(4)
    ]


def _run(config_file, tmp_path, repo_root, **kwargs):
    return execute(
        config_file,
        run_id="test-run",
        runs_dir=tmp_path / "runs",
        repo_root=repo_root,
        loaded=tiny_loaded(),
        images=_images(),
        device="cpu",
        **kwargs,
    )


def test_a_run_writes_every_file_plan_md_lists(config_file, tmp_path):
    run_dir = _run(config_file, tmp_path, repo_root=tmp_path)
    for name in ("config.yaml", "metrics.json", "eval.log", "environment.txt"):
        assert (run_dir / name).is_file(), name
    metrics = json.loads((run_dir / "metrics.json").read_text())
    assert metrics["finished"] is True
    assert metrics["image_ids"] == ["img0.png", "img1.png", "img2.png"]
    assert set(metrics["methods"]) == {"gradcam", "saliency", "integrated_gradients"}
    assert metrics["model"]["score"] == "logit"
    assert metrics["device"].startswith("cpu")
    for figure in metrics["figures"]:
        assert (run_dir / figure).is_file()
    assert "figures/method_agreement.png" in metrics["figures"]
    assert len(metrics["method_agreement"]["pairs"]) == 3
    assert "reportable" in (run_dir / "eval.log").read_text()


def test_outside_a_clean_git_tree_a_run_is_not_reportable(config_file, tmp_path):
    metrics = json.loads((_run(config_file, tmp_path, tmp_path) / "metrics.json").read_text())
    assert metrics["reportable"] is False
    assert any("uncommitted" in r for r in metrics["not_reportable_because"])


def test_a_finished_run_on_a_clean_tree_is_reportable(config_file, tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid"]
    subprocess.run([*git, "init", "-q"], cwd=repo, check=True)
    (repo / "README").write_text("x")
    subprocess.run([*git, "add", "README"], cwd=repo, check=True)
    subprocess.run([*git, "commit", "-qm", "init"], cwd=repo, check=True)
    metrics = json.loads((_run(config_file, tmp_path, repo) / "metrics.json").read_text())
    assert metrics["reportable"] is True, metrics["not_reportable_because"]
    assert len(metrics["git_revision"]) == 40


def test_overrides_land_in_the_resolved_config(config_file, tmp_path):
    run_dir = _run(
        config_file, tmp_path, tmp_path, overrides=Overrides(methods=("saliency",), num_images=2)
    )
    resolved = yaml.safe_load((run_dir / "config.yaml").read_text())
    assert resolved["explain"]["methods"] == ["saliency"]
    assert resolved["eval"]["num_images"] == 2
    metrics = json.loads((run_dir / "metrics.json").read_text())
    assert len(metrics["image_ids"]) == 2


def test_a_failed_run_still_writes_metrics_and_says_why(config_file, tmp_path):
    with pytest.raises(ValueError):
        execute(
            config_file,
            run_id="broken",
            runs_dir=tmp_path / "runs",
            repo_root=tmp_path,
            loaded=tiny_loaded(),
            images=[],
        )
    metrics = json.loads((tmp_path / "runs" / "broken" / "metrics.json").read_text())
    assert metrics["finished"] is False
    assert metrics["reportable"] is False
    assert "the run did not finish" in metrics["not_reportable_because"]


def test_image_dir_override_switches_the_source_to_a_folder(config_file, tmp_path):
    from explainvision.config import load_config
    from explainvision.runner import resolve_config

    assert resolve_config(load_config(config_file), Overrides(seed=7)).eval.seed == 7
    cfg = resolve_config(load_config(config_file), Overrides(image_dir="photos"))
    assert cfg.eval.images == "folder"
    assert cfg.eval.image_dir == "photos"
    with pytest.raises(ValueError):
        resolve_config(load_config(config_file), Overrides(num_images=0))


def test_a_regions_file_scores_the_pointing_game(config_file, tmp_path):
    regions = tmp_path / "boxes.json"
    regions.write_text(json.dumps({"img0.png": [[0, 0, 20, 20]], "img1.png": [[0, 0, 20, 20]]}))
    run_dir = _run(config_file, tmp_path, tmp_path, overrides=Overrides(regions=str(regions)))
    resolved = yaml.safe_load((run_dir / "config.yaml").read_text())
    assert resolved["eval"]["regions"] == str(regions)
    metrics = json.loads((run_dir / "metrics.json").read_text())
    assert metrics["pointing_game"]["status"] == "ran"
    assert metrics["pointing_game"]["images_with_region"] == 2
    assert metrics["methods"]["saliency"]["pointing_game"]["hits"] == 2
    log = (run_dir / "eval.log").read_text()
    assert "cover 2 of the images" in log
    assert "figures/pointing_first_region.png" in metrics["figures"]
    assert (run_dir / "figures" / "pointing_first_region.png").is_file()


def test_a_bad_regions_file_stops_the_run(config_file, tmp_path):
    from explainvision.regions import RegionsError

    with pytest.raises(RegionsError, match="does not exist"):
        _run(config_file, tmp_path, tmp_path, overrides=Overrides(regions="missing.json"))


def test_sensitivity_override_scores_max_sensitivity_and_lands_in_the_config(config_file, tmp_path):
    run_dir = _run(config_file, tmp_path, tmp_path, overrides=Overrides(sensitivity_images=1))
    metrics = json.loads((run_dir / "metrics.json").read_text())
    for method in metrics["methods"].values():
        assert method["max_sensitivity"]["images"] == 1
    saved = yaml.safe_load((run_dir / "config.yaml").read_text())
    assert saved["eval"]["sensitivity_images"] == 1


def test_a_negative_sensitivity_override_is_refused(config_file):
    from explainvision.config import load_config
    from explainvision.runner import resolve_config

    with pytest.raises(ValueError, match="sensitivity"):
        resolve_config(load_config(config_file), Overrides(sensitivity_images=-1))
