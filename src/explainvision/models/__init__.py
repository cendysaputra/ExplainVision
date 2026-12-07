"""Model loaders: the VisionClassify CIFAR-10 CNN and torchvision ImageNet networks."""

from __future__ import annotations

from pathlib import Path

from explainvision.config import ConfigError, ModelConfig
from explainvision.models.base import CheckpointMissingError, LoadedModel

__all__ = ["CheckpointMissingError", "LoadedModel", "load_model"]


def load_model(
    cfg: ModelConfig, *, pretrained: bool = True, checkpoint: str | Path | None = None
) -> LoadedModel:
    """Load the model a config names, in eval mode, on the CPU."""
    if cfg.family == "torchvision":
        from explainvision.models.torchvision_models import load_torchvision_model

        return load_torchvision_model(cfg, pretrained=pretrained)
    if cfg.family == "cifar10_cnn":
        from explainvision.models.cifar_cnn import load_cifar_cnn

        return load_cifar_cnn(cfg, checkpoint=checkpoint, pretrained=pretrained)
    raise ConfigError(f"unknown model family {cfg.family!r}")
