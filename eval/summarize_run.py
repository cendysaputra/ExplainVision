"""Print the README results table for one run directory.

    python eval/summarize_run.py eval/runs/<run-id>
    python eval/summarize_run.py eval/runs/<run-id> --draft   # not reportable, for a look only

Every value comes from that run's metrics.json, and the table links back to
the run directory. A run that is not reportable is refused unless --draft is
given, and a draft is labeled as one.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from explainvision.report import (
    NotReportableError,
    agreement_table,
    load_metrics,
    results_table,
    sensitivity_table,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--draft", action="store_true", help="allow a run that is not reportable")
    args = parser.parse_args(argv)
    try:
        metrics = load_metrics(args.run_dir)
        print(results_table(metrics, args.run_dir.as_posix(), allow_draft=args.draft), end="")
        for table in (agreement_table(metrics), sensitivity_table(metrics)):
            if table:
                print()
                print(table, end="")
    except (FileNotFoundError, NotReportableError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
