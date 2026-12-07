"""ImageNet-pretrained torchvision CNNs, named by constructor and weights enum."""

from __future__ import annotations

from typing import Any

import torchvision
from torchvision.models import get_model, get_weight

from explainvision.config import ConfigError, ModelConfig
from explainvision.models.base import LoadedModel
from explainvision.utils.preprocess import from_torchvision_weights


def resolve_weights(name: str) -> Any:
    """Look up a weights enum value such as ``ResNet50_Weights.IMAGENET1K_V2``."""
    try:
        return get_weight(name)
    except (ValueError, KeyError, AttributeError) as exc:
        raise ConfigError(f"torchvision has no weights named {name!r}") from exc


def load_torchvision_model(cfg: ModelConfig, *, pretrained: bool = True) -> LoadedModel:
    """Build the network from torchvision.

    ``pretrained=False`` builds the same architecture with random weights and
    no download; preprocessing and labels still come from the weights enum.
    Tests use it, and so does the randomization sanity check's reference.
    """
    if cfg.family != "torchvision" or not cfg.constructor or not cfg.weights:
        raise ConfigError("load_torchvision_model needs a torchvision model config")
    weights = resolve_weights(cfg.weights)
    try:
        model = get_model(cfg.constructor, weights=weights if pretrained else None)
    except ValueError as exc:
        raise ConfigError(f"torchvision has no model named {cfg.constructor!r}") from exc
    model.eval()
    labels = list(weights.meta["categories"])
    checkpoint_id = f"torchvision {torchvision.__version__} {cfg.weights}"
    if not pretrained:
        checkpoint_id += " (random init)"
    return LoadedModel(
        model=model,
        preprocessor=from_torchvision_weights(weights),
        labels=labels,
        config=cfg,
        checkpoint_id=checkpoint_id,
    )
