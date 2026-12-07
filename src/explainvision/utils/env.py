"""What a run records about the software it ran on."""

from __future__ import annotations

import platform
import subprocess
from importlib import metadata
from pathlib import Path

#: The libraries PLAN.md asks every run to record, by distribution name.
RECORDED = (
    "explainvision",
    "torch",
    "torchvision",
    "grad-cam",
    "captum",
    "opencv-python-headless",
    "matplotlib",
    "numpy",
    "streamlit",
)


def library_versions() -> dict[str, str]:
    """Installed versions, with ``python`` first. Missing ones say so."""
    versions = {"python": platform.python_version()}
    for name in RECORDED:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = "not installed"
    return versions


def _git(args: list[str], cwd: Path) -> str | None:
    try:
        result = subprocess.run(
            ["git", *args], cwd=cwd, capture_output=True, text=True, check=True, timeout=10
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip()


def git_revision(cwd: str | Path = ".") -> str | None:
    """The commit checked out in ``cwd``, or ``None`` outside a git tree."""
    return _git(["rev-parse", "HEAD"], Path(cwd))


def git_is_clean(cwd: str | Path = ".") -> bool:
    """True only when ``cwd`` is a git tree with no uncommitted tracked changes."""
    status = _git(["status", "--porcelain", "--untracked-files=no"], Path(cwd))
    return status == ""


def device_description(device: object | None = None) -> str:
    """A readable name for ``device`` (a ``torch.device`` or its string).

    With no argument it describes the device ``auto`` would pick.
    """
    import torch

    if device is None:
        from explainvision.utils.device import resolve_device

        device = resolve_device("auto")
    kind = torch.device(device).type  # type: ignore[call-overload]
    if kind == "cuda":
        index = torch.device(device).index or 0  # type: ignore[call-overload]
        return f"cuda: {torch.cuda.get_device_name(index)}"
    if kind == "mps":
        return f"mps: {platform.machine()}"
    return f"cpu: {platform.processor() or platform.machine()}"
