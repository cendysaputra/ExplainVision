"""Download the CIFAR-10 test split into data/ (gitignored).

    python eval/download_cifar10.py [--root data]

torchvision fetches the official archive from the University of Toronto and
checks its MD5 before unpacking. CIFAR-10 keeps its own terms; see
https://www.cs.toronto.edu/~kriz/cifar.html.
"""

from __future__ import annotations

import argparse
import sys

from explainvision.datasets import DEFAULT_ROOT, cifar10_label_names, download_cifar10


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", default=str(DEFAULT_ROOT), help="where data/ lives")
    args = parser.parse_args(argv)
    folder = download_cifar10(args.root)
    print(f"CIFAR-10 is in {folder}")
    print("classes:", ", ".join(cifar10_label_names(args.root)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
