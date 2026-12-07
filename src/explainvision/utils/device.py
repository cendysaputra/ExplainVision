"""Choosing where the model runs: ``auto``, ``cpu``, ``cuda`` or ``mps``."""

from __future__ import annotations

import torch

CHOICES = ("auto", "cpu", "cuda", "mps")


def mps_available() -> bool:
    backend = getattr(torch.backends, "mps", None)
    return bool(backend is not None and backend.is_available())


def resolve_device(name: str = "auto") -> torch.device:
    """The device to use; ``auto`` prefers CUDA, then Apple's MPS, then the CPU.

    Asking for a device that is not there is an error rather than a quiet
    fallback, so a timing labeled ``cuda`` was really measured on a GPU.
    """
    if name not in CHOICES:
        raise ValueError(f"unknown device {name!r}; choose from {', '.join(CHOICES)}")
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if mps_available():
            return torch.device("mps")
        return torch.device("cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but torch.cuda.is_available() is False")
    if name == "mps" and not mps_available():
        raise ValueError("MPS was requested but this PyTorch build cannot use it")
    return torch.device(name)
