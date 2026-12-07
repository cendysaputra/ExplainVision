"""Evaluate every configured explanation method and write a run directory.

    python eval/run_explanations.py --config configs/resnet50.yaml
    python eval/run_explanations.py --config configs/cifar10_cnn.yaml \
        --checkpoint checkpoints/cifar10_cnn.pt --num-images 100

The run lands in eval/runs/<run-id>/ with config.yaml, metrics.json,
eval.log, environment.txt and figures/. metrics.json says "reportable": true
only when the run finished on a clean git tree with trained weights and every
method covered the full image list. See PLAN.md, Evaluation plan.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from explainvision.config import ALL_METHODS, ConfigError
from explainvision.datasets import DEFAULT_ROOT, DatasetMissingError
from explainvision.models.base import CheckpointMissingError
from explainvision.rundir import RUNS_DIR
from explainvision.runner import Overrides, execute
from explainvision.utils.device import CHOICES as DEVICE_CHOICES


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--run-id", help="folder name under the runs directory")
    parser.add_argument("--runs-dir", type=Path, default=RUNS_DIR)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--methods", nargs="+", choices=ALL_METHODS, help="override the config")
    parser.add_argument("--num-images", type=int, help="override eval.num_images")
    parser.add_argument("--checkpoint", help="weight file for the CIFAR-10 CNN")
    parser.add_argument("--image-dir", help="evaluate the images in this folder instead")
    parser.add_argument("--regions", help="JSON boxes per image id, for the pointing game")
    parser.add_argument("--seed", type=int, help="override eval.seed")
    parser.add_argument(
        "--sensitivity-images",
        type=int,
        help="override eval.sensitivity_images; 0 turns max-sensitivity off",
    )
    parser.add_argument("--device", default="cpu", choices=DEVICE_CHOICES, help="auto picks a GPU")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    overrides = Overrides(
        methods=tuple(args.methods) if args.methods else None,
        num_images=args.num_images,
        checkpoint=args.checkpoint,
        image_dir=args.image_dir,
        regions=args.regions,
        seed=args.seed,
        sensitivity_images=args.sensitivity_images,
    )
    try:
        run_dir = execute(
            args.config,
            overrides=overrides,
            run_id=args.run_id,
            runs_dir=args.runs_dir,
            data_root=args.data_root,
            device=args.device,
        )
    except (
        ConfigError,
        CheckpointMissingError,
        DatasetMissingError,
        FileExistsError,
        ValueError,
    ) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(f"run written to {run_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
