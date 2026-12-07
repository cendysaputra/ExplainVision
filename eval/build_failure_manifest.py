"""Write the failure-gallery manifest from the CIFAR-10 test split.

    python eval/build_failure_manifest.py --checkpoint checkpoints/cifar10_cnn.pt

The script walks the test set in dataset order, keeps an image whose top-1
class differs from its label, and stops taking a true class at --cap rows
(four by default). It writes eval/manifests/<model>_failures.json, which the
gallery tab of the Streamlit app reads. No heatmap is computed here.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from explainvision.config import ConfigError, load_config
from explainvision.datasets import DEFAULT_ROOT, DatasetMissingError, iter_cifar10_test
from explainvision.models.base import CheckpointMissingError
from explainvision.utils.env import git_revision
from explainvision.utils.manifest import DEFAULT_CAP, build_manifest, default_path, write_manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=Path("configs/cifar10_cnn.yaml"))
    parser.add_argument("--checkpoint", help="weight file for the CIFAR-10 CNN")
    parser.add_argument("--cap", type=int, default=DEFAULT_CAP, help="rows per true class")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--out", type=Path, help="default: eval/manifests/<model>_failures.json")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        cfg = load_config(args.config)
        if len(cfg.model.labels or []) != 10:
            raise ConfigError("the failure manifest reads CIFAR-10, so the model needs 10 labels")
        images = iter_cifar10_test(args.data_root)
        first = next(images)
        from explainvision.models import load_model

        loaded = load_model(cfg.model, checkpoint=args.checkpoint)
    except (ConfigError, CheckpointMissingError, DatasetMissingError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    def all_images():
        yield first
        yield from images

    manifest = build_manifest(loaded, all_images(), cap=args.cap, git_revision=git_revision("."))
    path = write_manifest(manifest, args.out or default_path(cfg.model.name))
    print(f"scanned {manifest.scanned} test images, kept {len(manifest.rows)} failures")
    print(f"manifest written to {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
