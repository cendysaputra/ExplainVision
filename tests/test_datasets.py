import pickle

import numpy as np
import pytest
from PIL import Image

from explainvision.config import EvalConfig
from explainvision.datasets import (
    CIFAR10_FOLDER,
    DatasetMissingError,
    cifar10_label_names,
    eval_images,
    iter_cifar10_test,
    iter_folder,
)


@pytest.fixture
def fake_cifar(tmp_path):
    folder = tmp_path / CIFAR10_FOLDER
    folder.mkdir()
    data = np.zeros((5, 3 * 32 * 32), dtype=np.uint8)
    for i in range(5):
        data[i, :1024] = i * 10  # red channel encodes the index
    with (folder / "test_batch").open("wb") as handle:
        pickle.dump({b"data": data, b"labels": [3, 1, 4, 1, 5]}, handle)
    names = [n.encode() for n in ("airplane", "automobile", "bird", "cat", "deer", "dog")]
    with (folder / "batches.meta").open("wb") as handle:
        pickle.dump({b"label_names": names}, handle)
    return tmp_path


def test_cifar_images_come_in_dataset_order(fake_cifar):
    images = list(iter_cifar10_test(fake_cifar))
    assert [im.image_id for im in images] == [f"cifar10_test/{i}" for i in range(5)]
    assert [im.label for im in images] == [3, 1, 4, 1, 5]
    assert images[2].image.size == (32, 32)
    assert images[2].image.getpixel((0, 0)) == (20, 0, 0)


def test_cifar_limit_and_label_names(fake_cifar):
    assert len(list(iter_cifar10_test(fake_cifar, limit=2))) == 2
    assert cifar10_label_names(fake_cifar)[3] == "cat"


def test_missing_cifar_names_the_download_script(tmp_path):
    with pytest.raises(DatasetMissingError, match="download_cifar10"):
        next(iter_cifar10_test(tmp_path))


def test_folder_images_are_sorted_and_unlabeled(tmp_path):
    for name in ("b.png", "a.jpg", "notes.txt"):
        path = tmp_path / name
        if name.endswith(".txt"):
            path.write_text("not an image")
        else:
            Image.new("RGB", (8, 8)).save(path)
    images = list(iter_folder(tmp_path))
    assert [im.image_id for im in images] == ["a.jpg", "b.png"]
    assert all(im.label is None for im in images)


def test_empty_or_missing_folder(tmp_path):
    with pytest.raises(DatasetMissingError, match="no PNG"):
        list(iter_folder(tmp_path))
    with pytest.raises(DatasetMissingError, match="does not exist"):
        list(iter_folder(tmp_path / "nope"))


def test_eval_images_follows_the_config(fake_cifar):
    cfg = EvalConfig(num_images=3)
    assert len(eval_images(cfg, root=fake_cifar)) == 3
    folder = fake_cifar / "imgs"
    folder.mkdir()
    Image.new("RGB", (8, 8)).save(folder / "x.png")
    cfg = EvalConfig(images="folder", image_dir=str(folder), num_images=3)
    assert [im.image_id for im in eval_images(cfg)] == ["x.png"]


def test_single_cifar_image_by_index_and_id(fake_cifar):
    from explainvision.datasets import cifar10_test_image, image_by_id

    item = cifar10_test_image(3, fake_cifar)
    assert item.label == 1
    assert item.image.getpixel((0, 0)) == (30, 0, 0)
    assert image_by_id("cifar10_test/4", fake_cifar).label == 5
    with pytest.raises(IndexError):
        cifar10_test_image(5, fake_cifar)


def test_image_by_id_reads_a_file_and_reports_a_missing_one(tmp_path):
    from explainvision.datasets import image_by_id

    path = tmp_path / "x.png"
    Image.new("RGB", (8, 8)).save(path)
    assert image_by_id(str(path)).label is None
    with pytest.raises(DatasetMissingError):
        image_by_id(str(tmp_path / "gone.png"))
