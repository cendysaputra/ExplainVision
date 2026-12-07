"""Run directories: ``eval/runs/<run-id>/`` and what goes in them.

PLAN.md, *What a reportable run contains*:

- ``config.yaml``: the resolved config the run used,
- ``metrics.json``: the values, with ``"reportable": true`` only for a run
  that finished on a clean git tree,
- ``eval.log``: the console log of the script,
- ``environment.txt``: library versions, device and git revision,
- ``figures/``: the figures the metrics refer to.
"""

from __future__ import annotations

import json
import logging
import math
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from explainvision.config import Config
from explainvision.utils.env import device_description, git_revision, library_versions

RUNS_DIR = Path("eval") / "runs"
_SAFE = re.compile(r"[^A-Za-z0-9._-]+")


def make_run_id(name: str, revision: str | None = None, now: datetime | None = None) -> str:
    """``<UTC time>-<config name>[-<short revision>]``, safe as a folder name."""
    stamp = (now or datetime.now(timezone.utc)).strftime("%Y%m%dT%H%M%SZ")
    parts = [stamp, _SAFE.sub("-", name).strip("-") or "run"]
    if revision:
        parts.append(revision[:7])
    return "-".join(parts)


def create_run_dir(run_id: str, base: str | Path = RUNS_DIR) -> Path:
    """Make a new, empty run directory; an existing run is never overwritten."""
    if not run_id or _SAFE.search(run_id) or run_id in {".", ".."}:
        raise ValueError(f"run id {run_id!r} may only use letters, digits, '.', '_' and '-'")
    path = Path(base) / run_id
    if path.exists():
        raise FileExistsError(f"run directory {path} already exists; pick another --run-id")
    (path / "figures").mkdir(parents=True)
    return path


def write_config(run_dir: Path, cfg: Config) -> Path:
    path = run_dir / "config.yaml"
    header = f"# Resolved config for this run. Source: {cfg.source or 'built in code'}\n"
    path.write_text(header + yaml.safe_dump(cfg.to_dict(), sort_keys=False), encoding="utf-8")
    return path


def environment_text(repo_root: str | Path = ".") -> str:
    lines = [f"{name}: {version}" for name, version in library_versions().items()]
    lines.append(f"device: {device_description()}")
    lines.append(f"git revision: {git_revision(repo_root) or 'unknown (not a git tree)'}")
    return "\n".join(lines) + "\n"


def write_environment(run_dir: Path, repo_root: str | Path = ".") -> Path:
    path = run_dir / "environment.txt"
    path.write_text(environment_text(repo_root), encoding="utf-8")
    return path


def attach_log(run_dir: Path, name: str = "explainvision.eval") -> logging.Logger:
    """A logger that writes to ``eval.log`` in the run directory and to the console."""
    logger = logging.getLogger(f"{name}.{run_dir.name}")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    for handler in (
        logging.FileHandler(run_dir / "eval.log", encoding="utf-8"),
        logging.StreamHandler(),
    ):
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger


def close_log(logger: logging.Logger) -> None:
    for handler in list(logger.handlers):
        handler.close()
        logger.removeHandler(handler)


def _plain(value: Any) -> Any:
    """Turn numpy scalars and arrays into JSON values; NaN becomes ``null``."""
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return _plain(value.tolist())
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def write_metrics(run_dir: Path, metrics: dict[str, Any]) -> Path:
    path = run_dir / "metrics.json"
    path.write_text(json.dumps(_plain(metrics), indent=2) + "\n", encoding="utf-8")
    return path


def reportability(
    *,
    finished: bool,
    clean_at_start: bool,
    clean_at_end: bool,
    incomplete_methods: list[str],
    random_weights: bool,
) -> tuple[bool, list[str]]:
    """Whether a run may be quoted, and every reason it may not."""
    reasons = []
    if not finished:
        reasons.append("the run did not finish")
    if not (clean_at_start and clean_at_end):
        reasons.append("the git tree had uncommitted changes")
    if incomplete_methods:
        reasons.append("methods did not finish every image: " + ", ".join(incomplete_methods))
    if random_weights:
        reasons.append("the model ran with random weights")
    return not reasons, reasons
