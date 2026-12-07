"""Print the tensors in a weight file, and compare them with a model config.

Use it to pin the VisionClassify CNN: point it at the weight file, read the
layer shapes, and edit ``configs/cifar10_cnn.yaml`` until it reports no
differences.

    python eval/inspect_checkpoint.py checkpoints/cnn.pt
    python eval/inspect_checkpoint.py checkpoints/cnn.pt --config configs/cifar10_cnn.yaml
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from explainvision.config import load_config
from explainvision.models.cifar_cnn import compare_with_config, describe_checkpoint, sha256_of


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--config", type=Path, help="a cifar10_cnn config to compare against")
    args = parser.parse_args(argv)

    print(f"file:   {args.checkpoint}")
    print(f"sha256: {sha256_of(args.checkpoint)}")
    for name, shape in describe_checkpoint(args.checkpoint):
        print(f"  {name:48s} {shape}")
    if args.config:
        problems = compare_with_config(args.checkpoint, load_config(args.config).model)
        if problems:
            print(f"\n{len(problems)} difference(s) from {args.config}:")
            for line in problems:
                print(f"  {line}")
            return 1
        print(f"\nThe weights match {args.config}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
