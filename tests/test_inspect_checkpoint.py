import importlib.util
from pathlib import Path

import torch

from explainvision.config import load_config
from explainvision.models.cifar_cnn import build_network, compare_with_config

ROOT = Path(__file__).resolve().parents[1]


def _script():
    spec = importlib.util.spec_from_file_location(
        "inspect_checkpoint", ROOT / "eval/inspect_checkpoint.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_matching_weights_report_no_differences(tmp_path, configs_dir, capsys):
    cfg = load_config(configs_dir / "cifar10_cnn.yaml").model
    path = tmp_path / "w.pt"
    torch.save(build_network(cfg).state_dict(), path)
    assert compare_with_config(path, cfg) == []
    assert _script().main([str(path), "--config", str(configs_dir / "cifar10_cnn.yaml")]) == 0
    assert "match" in capsys.readouterr().out


def test_differences_are_listed(tmp_path, configs_dir, capsys):
    path = tmp_path / "w.pt"
    torch.save({"features.0.weight": torch.zeros(16, 3, 3, 3), "extra": torch.zeros(1)}, path)
    assert _script().main([str(path), "--config", str(configs_dir / "cifar10_cnn.yaml")]) == 1
    out = capsys.readouterr().out
    assert "shape differs for features.0.weight" in out
    assert "not in the configured network: extra" in out
