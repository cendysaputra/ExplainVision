import json

import numpy as np
import pytest
from PIL import Image

from explainvision.datasets import EvalImage
from explainvision.utils.manifest import (
    ManifestError,
    build_manifest,
    default_path,
    read_manifest,
    write_manifest,
)
from helpers import tiny_loaded


def _images(count=30, seed=0):
    rng = np.random.default_rng(seed)
    return [
        EvalImage(
            f"cifar10_test/{i}",
            Image.fromarray(rng.integers(0, 255, (16, 16, 3), dtype=np.uint8)),
            int(rng.integers(0, 3)),
        )
        for i in range(count)
    ]


def test_manifest_keeps_only_failures_in_dataset_order_and_caps_each_class():
    loaded = tiny_loaded()
    images = _images()
    manifest = build_manifest(loaded, images, cap=2, batch_size=7)
    order = [int(r.image_id.split("/")[1]) for r in manifest.rows]
    assert order == sorted(order)
    for row in manifest.rows:
        assert row.true_label != row.predicted
        assert row.true_name == loaded.labels[row.true_label]
        assert 0.0 < row.probability <= 1.0
    counts = np.bincount([r.true_label for r in manifest.rows], minlength=3)
    assert counts.max() <= 2
    assert manifest.scanned <= len(images)


def test_manifest_stops_scanning_once_every_class_is_full():
    loaded = tiny_loaded()
    manifest = build_manifest(loaded, _images(300), cap=1, batch_size=1)
    if len(manifest.rows) == 3:
        last = int(manifest.rows[-1].image_id.split("/")[1])
        assert manifest.scanned == last + 1


def test_manifest_batching_does_not_change_the_result():
    loaded = tiny_loaded()
    images = _images(40, seed=3)
    one = build_manifest(loaded, images, cap=3, batch_size=1)
    many = build_manifest(loaded, images, cap=3, batch_size=16)
    key = [(r.image_id, r.true_label, r.predicted) for r in one.rows]
    assert key == [(r.image_id, r.true_label, r.predicted) for r in many.rows]
    for a, b in zip(one.rows, many.rows, strict=True):
        assert a.probability == pytest.approx(b.probability, rel=1e-5)


def test_manifest_needs_labels_and_a_positive_cap():
    loaded = tiny_loaded()
    unlabeled = [EvalImage("x", Image.new("RGB", (16, 16)))]
    with pytest.raises(ValueError, match="no label"):
        build_manifest(loaded, unlabeled)
    with pytest.raises(ValueError):
        build_manifest(loaded, _images(3), cap=0)


def test_manifest_round_trip_and_missing_file(tmp_path):
    loaded = tiny_loaded()
    manifest = build_manifest(loaded, _images(), cap=2, git_revision="abc")
    path = write_manifest(manifest, tmp_path / "m" / "tiny_failures.json")
    assert read_manifest(path) == manifest
    assert read_manifest(tmp_path / "missing.json") is None
    assert default_path("tiny").name == "tiny_failures.json"
    assert default_path("VisionClassify CIFAR-10 CNN").name == (
        "visionclassify-cifar-10-cnn_failures.json"
    )


def test_unreadable_manifests_raise(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text("not json")
    with pytest.raises(ManifestError):
        read_manifest(bad)
    bad.write_text(json.dumps({"version": 99}))
    with pytest.raises(ManifestError, match="version"):
        read_manifest(bad)
