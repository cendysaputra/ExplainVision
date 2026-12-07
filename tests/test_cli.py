import numpy as np
import pytest
import torch
from PIL import Image

from explainvision.cli import main
from explainvision.config import load_config
from explainvision.models.cifar_cnn import build_network


def _checkpoint(tmp_path, configs_dir):
    cfg = load_config(configs_dir / "cifar10_cnn.yaml").model
    torch.manual_seed(0)
    path = tmp_path / "cnn.pt"
    torch.save(build_network(cfg).state_dict(), path)
    return path


def _image(tmp_path):
    path = tmp_path / "photo.png"
    rng = np.random.default_rng(0)
    Image.fromarray(rng.integers(0, 255, (48, 64, 3), dtype=np.uint8)).save(path)
    return path


def test_explain_writes_a_figure(tmp_path, configs_dir, capsys):
    out = tmp_path / "cmp.png"
    code = main(
        [
            "explain",
            str(_image(tmp_path)),
            "--config",
            str(configs_dir / "cifar10_cnn.yaml"),
            "--checkpoint",
            str(_checkpoint(tmp_path, configs_dir)),
            "--methods",
            "gradcam",
            "saliency",
            "--k",
            "3",
            "--out",
            str(out),
            "--device",
            "cpu",
        ]
    )
    text = capsys.readouterr().out
    assert code == 0
    assert out.is_file()
    assert "on cpu" in text
    assert "explaining class" in text
    assert "gradcam" in text and "8x8 map" in text
    assert "saliency" in text and "32x32 map" in text
    assert "agreement (Spearman" in text
    assert "gradcam / saliency:" in text


def test_explain_without_a_checkpoint_says_so(tmp_path, configs_dir, capsys):
    code = main(
        ["explain", str(_image(tmp_path)), "--config", str(configs_dir / "cifar10_cnn.yaml")]
    )
    assert code == 2
    assert "checkpoint" in capsys.readouterr().err


def test_layers_marks_the_default(configs_dir, capsys):
    assert main(["layers", "--config", str(configs_dir / "cifar10_cnn.yaml")]) == 0
    out = capsys.readouterr().out
    assert "features.19" in out and "<- default" in out
    assert "classifier" not in out


def test_check_lists_versions(capsys):
    assert main(["check"]) == 0
    assert "torch" in capsys.readouterr().out


def test_app_command_points_streamlit_at_the_page():
    import sys

    from explainvision.cli import app_command, app_script

    assert app_script().name == "streamlit_app.py"
    assert app_script().is_file()
    command = app_command(8600)
    assert command[:4] == [sys.executable, "-m", "streamlit", "run"]
    assert command[-2:] == ["--server.port", "8600"]


def test_explain_can_write_json_and_maps(tmp_path, configs_dir, capsys):
    import json

    summary = tmp_path / "out" / "summary.json"
    maps = tmp_path / "maps"
    code = main(
        [
            "explain",
            str(_image(tmp_path)),
            "--config",
            str(configs_dir / "cifar10_cnn.yaml"),
            "--checkpoint",
            str(_checkpoint(tmp_path, configs_dir)),
            "--methods",
            "gradcam",
            "--out",
            str(tmp_path / "cmp.png"),
            "--json",
            str(summary),
            "--save-maps",
            str(maps),
        ]
    )
    assert code == 0
    data = json.loads(summary.read_text())
    assert data["device"] == "cpu"
    assert data["methods"]["gradcam"]["grid"] == [8, 8]
    assert sorted(p.name for p in maps.iterdir()) == ["gradcam_heatmap.npy", "gradcam_raw.npy"]
    assert "saved 2 map files" in capsys.readouterr().out


def test_batch_explains_a_folder(tmp_path, configs_dir, capsys):
    folder = tmp_path / "photos"
    folder.mkdir()
    _image(folder)
    out = tmp_path / "explained"
    code = main(
        [
            "batch",
            str(folder),
            "--config",
            str(configs_dir / "cifar10_cnn.yaml"),
            "--checkpoint",
            str(_checkpoint(tmp_path, configs_dir)),
            "--methods",
            "gradcam",
            "--out-dir",
            str(out),
        ]
    )
    assert code == 0
    assert (out / "photo.png").is_file() and (out / "index.json").is_file()
    assert (out / "index.html").is_file()
    printed = capsys.readouterr().out
    assert "explained 1 images" in printed
    assert "index.html to look through them" in printed


def test_batch_on_an_empty_folder_exits_2(tmp_path, configs_dir, capsys):
    (tmp_path / "empty").mkdir()
    code = main(
        [
            "batch",
            str(tmp_path / "empty"),
            "--out-dir",
            str(tmp_path / "out"),
            "--config",
            str(configs_dir / "cifar10_cnn.yaml"),
            "--checkpoint",
            str(_checkpoint(tmp_path, configs_dir)),
        ]
    )
    assert code == 2
    assert "no PNG" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


def test_methods_lists_every_method_and_marks_the_enabled_ones(configs_dir, capsys):
    from explainvision.config import ALL_METHODS

    assert main(["methods", "--config", str(configs_dir / "resnet50.yaml")]) == 0
    lines = capsys.readouterr().out.splitlines()
    rows = {line[1:].split()[0]: line for line in lines[1:-1]}
    assert set(rows) == set(ALL_METHODS)
    assert rows["gradcam"].startswith("*") and "cam" in rows["gradcam"]
    assert rows["lime"].startswith(" ") and "optional" in rows["lime"]
    assert "extra CAM" in rows["eigencam"]


def test_score_prints_both_areas_per_method(tmp_path, configs_dir, capsys):
    code = main(
        [
            "score",
            str(_image(tmp_path)),
            "--config",
            str(configs_dir / "cifar10_cnn.yaml"),
            "--checkpoint",
            str(_checkpoint(tmp_path, configs_dir)),
            "--methods",
            "gradcam",
            "saliency",
        ]
    )
    out = capsys.readouterr().out
    assert code == 0
    rows = [line.split() for line in out.splitlines() if line.startswith(("gradcam", "saliency"))]
    assert [r[0] for r in rows] == ["gradcam", "saliency"]
    for row in rows:
        assert 0.0 <= float(row[1]) <= 1.0 and 0.0 <= float(row[2]) <= 1.0
    assert "lower is better" in out


def test_score_adds_max_sensitivity_when_asked(tmp_path, configs_dir, capsys):
    args = [
        "score",
        str(_image(tmp_path)),
        "--config",
        str(configs_dir / "cifar10_cnn.yaml"),
        "--checkpoint",
        str(_checkpoint(tmp_path, configs_dir)),
        "--methods",
        "saliency",
    ]
    assert main([*args, "--noise", "2"]) == 0
    out = capsys.readouterr().out
    row = next(line.split() for line in out.splitlines() if line.startswith("saliency"))
    assert len(row) == 4 and float(row[3]) >= 0.0
    assert "max-sensitivity" in out and "not the same as more faithful" in out
    assert main([*args, "--noise", "-1"]) == 2
    assert "--noise" in capsys.readouterr().err


def test_classes_draws_one_panel_per_top_class(tmp_path, configs_dir, capsys):
    out = tmp_path / "classes.png"
    code = main(
        [
            "classes",
            str(_image(tmp_path)),
            "--config",
            str(configs_dir / "cifar10_cnn.yaml"),
            "--checkpoint",
            str(_checkpoint(tmp_path, configs_dir)),
            "--top",
            "2",
            "--out",
            str(out),
        ]
    )
    assert code == 0
    assert out.is_file()
    assert (
        len([line for line in capsys.readouterr().out.splitlines() if line.startswith("  ")]) == 2
    )


def test_classes_rejects_more_classes_than_the_model_has(tmp_path, configs_dir, capsys):
    code = main(
        [
            "classes",
            str(_image(tmp_path)),
            "--config",
            str(configs_dir / "cifar10_cnn.yaml"),
            "--checkpoint",
            str(_checkpoint(tmp_path, configs_dir)),
            "--top",
            "11",
        ]
    )
    assert code == 2
    assert "--top must be between 1 and 10" in capsys.readouterr().err


@pytest.mark.parametrize("command", ["explain", "classes"])
def test_outline_flag_draws_a_different_figure(tmp_path, configs_dir, capsys, command):

    image = _image(tmp_path)
    checkpoint = _checkpoint(tmp_path, configs_dir)
    base = [command, str(image), "--config", str(configs_dir / "cifar10_cnn.yaml")]
    base += ["--checkpoint", str(checkpoint)]
    base += ["--methods", "gradcam"] if command == "explain" else ["--method", "gradcam"]
    plain, outlined = tmp_path / "plain.png", tmp_path / "outlined.png"
    assert main([*base, "--out", str(plain)]) == 0
    assert main([*base, "--out", str(outlined), "--outline", "0.2"]) == 0
    assert not np.array_equal(np.asarray(Image.open(plain)), np.asarray(Image.open(outlined)))


@pytest.mark.parametrize("value", ["0", "1.5", "-0.1"])
def test_outline_refuses_a_share_outside_zero_to_one(tmp_path, value, capsys):
    with pytest.raises(SystemExit):
        main(["explain", str(tmp_path / "x.png"), "--outline", value])
    assert "at most 1" in capsys.readouterr().err


def test_explain_takes_a_class_by_name_and_refuses_a_partial_one(tmp_path, configs_dir, capsys):
    base = [
        "explain",
        str(_image(tmp_path)),
        "--config",
        str(configs_dir / "cifar10_cnn.yaml"),
        "--checkpoint",
        str(_checkpoint(tmp_path, configs_dir)),
        "--methods",
        "saliency",
        "--out",
        str(tmp_path / "cmp.png"),
    ]
    assert main([*base, "--class", "Cat"]) == 0
    assert "explaining class 3 (cat)" in capsys.readouterr().out
    assert main([*base, "--class", "auto"]) == 2
    err = capsys.readouterr().err
    assert "close: 1 'automobile'" in err


def test_labels_lists_every_class_with_its_index(configs_dir, capsys):
    assert main(["labels", "--config", str(configs_dir / "cifar10_cnn.yaml")]) == 0
    rows = capsys.readouterr().out.splitlines()
    assert len(rows) == 10
    assert rows[3].split() == ["3", "cat"]


def test_labels_searches_without_downloading_weights(configs_dir, capsys):
    assert main(["labels", "tabby", "--config", str(configs_dir / "resnet50.yaml")]) == 0
    assert capsys.readouterr().out.split() == ["281", "tabby"]
    assert main(["labels", "no such thing", "--config", str(configs_dir / "resnet50.yaml")]) == 1
    assert "no label contains" in capsys.readouterr().err
