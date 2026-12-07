"""Image lists for evaluation: the CIFAR-10 test split or a local folder.

Both readers return images in a fixed order, so a run's image ids can be
traced back and a per-class cap applied in dataset order means the same thing
on every machine. CIFAR-10 is read from the official Python batches
(``cifar-10-batches-py``) under ``data/``, which is gitignored.
"""

from __future__ import annotations

import pickle
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from explainvision.config import EvalConfig
from explainvision.utils.image import SUPPORTED_SUFFIXES, load_image

CIFAR10_FOLDER = "cifar-10-batches-py"
DEFAULT_ROOT = Path("data")


class DatasetMissingError(FileNotFoundError):
    """The image source named in the config is not on disk."""


@dataclass(frozen=True)
class EvalImage:
    """One image of an evaluation list."""

    #: ``cifar10_test/<index>`` or the file name relative to the folder.
    image_id: str
    image: Image.Image
    #: The true class index, or ``None`` when the source has no labels.
    label: int | None = None


def _unpickle(path: Path) -> dict:
    with path.open("rb") as handle:
        return pickle.load(handle, encoding="bytes")


def cifar10_dir(root: str | Path = DEFAULT_ROOT) -> Path:
    folder = Path(root) / CIFAR10_FOLDER
    if not (folder / "test_batch").is_file():
        raise DatasetMissingError(
            f"CIFAR-10 is not under {folder}. Run: python eval/download_cifar10.py --root {root}"
        )
    return folder


def cifar10_label_names(root: str | Path = DEFAULT_ROOT) -> list[str]:
    meta = _unpickle(cifar10_dir(root) / "batches.meta")
    return [name.decode("utf-8") for name in meta[b"label_names"]]


def iter_cifar10_test(
    root: str | Path = DEFAULT_ROOT, limit: int | None = None
) -> Iterator[EvalImage]:
    """The 10,000 test images in the order of the official batch."""
    batch = _unpickle(cifar10_dir(root) / "test_batch")
    data = np.asarray(batch[b"data"], dtype=np.uint8).reshape(-1, 3, 32, 32)
    labels = [int(v) for v in batch[b"labels"]]
    count = len(labels) if limit is None else min(limit, len(labels))
    for index in range(count):
        array = data[index].transpose(1, 2, 0)
        yield EvalImage(f"cifar10_test/{index}", Image.fromarray(array, "RGB"), labels[index])


def iter_folder(image_dir: str | Path, limit: int | None = None) -> Iterator[EvalImage]:
    """Supported images directly in ``image_dir``, sorted by file name, unlabeled."""
    folder = Path(image_dir)
    if not folder.is_dir():
        raise DatasetMissingError(f"image folder {folder} does not exist")
    files = sorted(p for p in folder.iterdir() if p.suffix.lower() in SUPPORTED_SUFFIXES)
    if not files:
        raise DatasetMissingError(f"no PNG, JPEG or WEBP images in {folder}")
    for path in files[:limit]:
        yield EvalImage(path.name, load_image(path))


def eval_images(cfg: EvalConfig, root: str | Path = DEFAULT_ROOT) -> list[EvalImage]:
    """The first ``cfg.num_images`` images of the configured source."""
    if cfg.images == "cifar10_test":
        return list(iter_cifar10_test(root, cfg.num_images))
    if cfg.image_dir is None:
        raise DatasetMissingError("eval.image_dir is not set")
    return list(iter_folder(cfg.image_dir, cfg.num_images))


def download_cifar10(root: str | Path = DEFAULT_ROOT) -> Path:
    """Fetch and unpack the official archive; torchvision checks its MD5."""
    from torchvision.datasets import CIFAR10

    CIFAR10(str(root), train=False, download=True)
    return cifar10_dir(root)
