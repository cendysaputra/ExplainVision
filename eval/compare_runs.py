"""Print deletion and insertion AUC side by side for several run directories.

    python eval/compare_runs.py eval/runs/<run-a> eval/runs/<run-b>
    python eval/compare_runs.py eval/runs/<run-a> eval/runs/<run-b> --draft

Useful to put two models, or two settings of the same model, next to each
other. Every value comes from the runs' own metrics.json; runs that are not
reportable are refused unless --draft is given.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from explainvision.report import NotReportableError, comparison_table, load_metrics


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dirs", type=Path, nargs="+")
    parser.add_argument("--draft", action="store_true", help="allow runs that are not reportable")
    args = parser.parse_args(argv)
    try:
        runs = {d.as_posix(): load_metrics(d) for d in args.run_dirs}
        print(comparison_table(runs, allow_draft=args.draft), end="")
    except (FileNotFoundError, NotReportableError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
