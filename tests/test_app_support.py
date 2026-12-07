from pathlib import Path

import numpy as np

from explainvision.app_support import (
    NO_CHECKPOINT,
    NO_MANIFEST,
    discover_configs,
    footer_text,
    gallery_state,
    grid_caption,
    load_model_state,
    needs_checkpoint_file,
)
from explainvision.config import Config, load_config
from explainvision.utils.manifest import Manifest, ManifestRow, write_manifest
from helpers import tiny_loaded


def test_configs_are_listed_with_the_cifar_model_first(configs_dir):
    found = discover_configs(configs_dir)
    assert [p.stem for p in found.values()][:3] == ["cifar10_cnn", "resnet50", "efficientnet"]
    assert "ResNet-50 (ImageNet)" in found
    assert all(isinstance(p, Path) for p in found.values())


def test_a_broken_config_is_left_out(tmp_path, configs_dir):
    (tmp_path / "bad.yaml").write_text("model: {}\n")
    (tmp_path / "good.yaml").write_text((configs_dir / "resnet50.yaml").read_text())
    assert list(discover_configs(tmp_path)) == ["ResNet-50 (ImageNet)"]


def test_unpinned_cifar_model_gives_the_no_checkpoint_state(configs_dir):
    cfg = load_config(configs_dir / "cifar10_cnn.yaml")
    assert needs_checkpoint_file(cfg)
    state = load_model_state(cfg)
    assert not state.ready
    assert state.message == NO_CHECKPOINT


def test_a_checkpoint_path_that_is_not_there_is_a_message(configs_dir, tmp_path):
    cfg = load_config(configs_dir / "cifar10_cnn.yaml")
    state = load_model_state(cfg, tmp_path / "missing.pt")
    assert not state.ready
    assert "missing.pt" in state.message


def test_footer_names_checkpoint_config_preprocessing_layer_and_revision():
    loaded = tiny_loaded()
    cfg = Config(model=loaded.config)
    text = footer_text(loaded, cfg, "configs/tiny.yaml", "features.3", revision="0123456789abcdef")
    assert "checkpoint: tiny" in text
    assert "config: configs/tiny.yaml" in text
    assert "target layer: features.3" in text
    assert "git revision: 0123456789ab" in text
    assert "checkpoint: none loaded" in footer_text(None, cfg, "c.yaml", "x", revision="")


def test_grid_caption_names_the_native_grid():
    assert grid_caption(np.zeros((7, 7))) == "raw map, native 7x7 grid"


def test_gallery_without_a_manifest_says_how_to_make_one(tmp_path):
    state = gallery_state("tiny", tmp_path / "none.json")
    assert state.manifest is None
    assert state.message == NO_MANIFEST


def test_gallery_with_rows_and_with_none(tmp_path):
    row = ManifestRow("cifar10_test/1", 1, "dog", 0, "cat", 0.7)
    path = write_manifest(
        Manifest("tiny", "tiny", 4, 10, "cifar10_test", rows=[row]), tmp_path / "m.json"
    )
    state = gallery_state("tiny", path)
    assert state.message is None and state.manifest.rows == [row]
    empty = write_manifest(Manifest("tiny", "tiny", 4, 10, "cifar10_test"), tmp_path / "e.json")
    assert "no misclassified" in gallery_state("tiny", empty).message


def test_an_unreadable_manifest_is_reported(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text("{")
    assert "could not be read" in gallery_state("tiny", bad).message
