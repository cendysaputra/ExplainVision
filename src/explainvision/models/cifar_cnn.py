"""The VisionClassify CIFAR-10 CNN, pinned by architecture, weight file and commit.

ExplainVision does not copy VisionClassify's code. A config describes the
network in one of two ways:

``architecture``
    A plain description of the conv stack and the head (see
    :func:`build_from_spec`). The module names it produces, such as
    ``features.9``, are the names a target layer refers to.

``module``
    An import path ``package.module:ClassName`` to the original class, for a
    checkout of VisionClassify that is importable.

Either way the weights are loaded with ``strict=True``, so a description
that does not match the checkpoint fails loudly instead of explaining a
half-initialized network. When the config pins a SHA-256 for the weight
file, a different file is refused.
"""

from __future__ import annotations

import hashlib
import importlib
from pathlib import Path
from typing import Any

import torch
from torch import nn

from explainvision.config import ConfigError, ModelConfig
from explainvision.models.base import CheckpointMissingError, LoadedModel
from explainvision.utils.preprocess import from_config


def _conv_block(in_ch: int, spec: dict[str, Any]) -> tuple[list[nn.Module], int]:
    out_ch = int(spec["out"])
    kernel = int(spec.get("kernel", 3))
    padding = int(spec.get("padding", kernel // 2))
    layers: list[nn.Module] = [
        nn.Conv2d(in_ch, out_ch, kernel_size=kernel, padding=padding, bias=not spec.get("bn"))
    ]
    if spec.get("bn"):
        layers.append(nn.BatchNorm2d(out_ch))
    layers.append(nn.ReLU(inplace=False))
    if spec.get("pool"):
        layers.append(nn.MaxPool2d(int(spec["pool"])))
    if spec.get("dropout"):
        layers.append(nn.Dropout(float(spec["dropout"])))
    return layers, out_ch


class SpecCNN(nn.Module):
    """A CNN built from a config description: ``features`` then ``classifier``."""

    def __init__(self, spec: dict[str, Any], num_classes: int = 10) -> None:
        super().__init__()
        blocks = spec.get("blocks")
        if not blocks:
            raise ConfigError("model.architecture.blocks must list at least one conv block")
        in_ch = int(spec.get("in_channels", 3))
        features: list[nn.Module] = []
        for block in blocks:
            if "out" not in block:
                raise ConfigError("every model.architecture.blocks entry needs 'out' channels")
            layers, in_ch = _conv_block(in_ch, block)
            features.extend(layers)
        self.features = nn.Sequential(*features)

        head = spec.get("head", {}) or {}
        pooling = head.get("pooling", "avg")
        classifier: list[nn.Module] = []
        if pooling == "avg":
            classifier += [nn.AdaptiveAvgPool2d(1), nn.Flatten()]
            width = in_ch
        elif pooling == "flatten":
            grid = int(head["grid"])
            classifier.append(nn.Flatten())
            width = in_ch * grid * grid
        else:
            raise ConfigError("model.architecture.head.pooling must be 'avg' or 'flatten'")
        for hidden in head.get("hidden", []) or []:
            classifier += [nn.Linear(width, int(hidden)), nn.ReLU(inplace=False)]
            if head.get("dropout"):
                classifier.append(nn.Dropout(float(head["dropout"])))
            width = int(hidden)
        classifier.append(nn.Linear(width, num_classes))
        self.classifier = nn.Sequential(*classifier)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def build_from_spec(spec: dict[str, Any], num_classes: int = 10) -> nn.Module:
    """Build the described network with fresh weights."""
    return SpecCNN(spec, num_classes=num_classes)


def import_class(path: str) -> type[nn.Module]:
    """Import ``package.module:ClassName``."""
    if ":" not in path:
        raise ConfigError("model.module must look like 'package.module:ClassName'")
    module_name, class_name = path.split(":", 1)
    try:
        module = importlib.import_module(module_name)
    except ImportError as exc:
        raise ConfigError(f"cannot import {module_name!r} for model.module: {exc}") from exc
    cls = getattr(module, class_name, None)
    if not isinstance(cls, type) or not issubclass(cls, nn.Module):
        raise ConfigError(f"{path!r} is not a torch.nn.Module class")
    return cls


def build_network(cfg: ModelConfig) -> nn.Module:
    """The CIFAR-10 network described by the config, with fresh weights."""
    if cfg.architecture:
        return build_from_spec(cfg.architecture, num_classes=len(cfg.labels or []) or 10)
    if cfg.module:
        return import_class(cfg.module)()
    raise ConfigError("model needs an architecture spec or a module import path")


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _state_dict_from(obj: Any) -> dict[str, torch.Tensor]:
    """Accept a bare state dict or the common ``{"model_state_dict": ...}`` wrappers."""
    if isinstance(obj, dict):
        for key in ("model_state_dict", "state_dict", "model"):
            if key in obj and isinstance(obj[key], dict):
                return obj[key]
        if all(isinstance(v, torch.Tensor) for v in obj.values()):
            return obj
    raise ConfigError("the checkpoint does not hold a state dict this loader understands")


def load_checkpoint(
    network: nn.Module, path: Path, expected_sha256: str | None = None
) -> nn.Module:
    """Load weights strictly; refuse a file whose hash differs from the pin."""
    if expected_sha256:
        actual = sha256_of(path)
        if actual.lower() != expected_sha256.lower():
            raise ConfigError(
                f"{path} has SHA-256 {actual}, but the config pins {expected_sha256}; "
                "a different weight file is a different model"
            )
    payload = torch.load(path, map_location="cpu", weights_only=True)
    state = _state_dict_from(payload)
    state = {k.removeprefix("module."): v for k, v in state.items()}
    try:
        network.load_state_dict(state, strict=True)
    except RuntimeError as exc:
        raise ConfigError(
            f"the weights in {path} do not match the configured architecture: {exc}"
        ) from exc
    return network


def load_cifar_cnn(
    cfg: ModelConfig, *, checkpoint: str | Path | None = None, pretrained: bool = True
) -> LoadedModel:
    """Load the pinned CIFAR-10 CNN.

    With ``pretrained=False`` the network keeps random weights; the app never
    does this, but tests and the randomization check do.
    """
    if cfg.family != "cifar10_cnn":
        raise ConfigError("load_cifar_cnn needs a cifar10_cnn model config")
    network = build_network(cfg)
    checkpoint_id = "random init"
    if pretrained:
        path_str = checkpoint or cfg.checkpoint
        if not path_str:
            raise CheckpointMissingError(
                "no checkpoint is configured for the CIFAR-10 CNN; set model.checkpoint "
                "to the VisionClassify weight file"
            )
        path = Path(path_str)
        if not path.is_file():
            raise CheckpointMissingError(f"checkpoint not found: {path}")
        load_checkpoint(network, path, cfg.checkpoint_sha256)
        commit = cfg.source_commit or "unpinned commit"
        checkpoint_id = f"{path.name} @ {commit}"
    network.eval()
    assert cfg.preprocess is not None and cfg.labels is not None
    return LoadedModel(
        model=network,
        preprocessor=from_config(cfg.preprocess, name=cfg.name),
        labels=list(cfg.labels),
        config=cfg,
        checkpoint_id=checkpoint_id,
    )


def describe_checkpoint(path: str | Path) -> list[tuple[str, tuple[int, ...]]]:
    """Tensor names and shapes in a weight file, in file order."""
    payload = torch.load(Path(path), map_location="cpu", weights_only=True)
    state = _state_dict_from(payload)
    return [(k.removeprefix("module."), tuple(v.shape)) for k, v in state.items()]


def compare_with_config(path: str | Path, cfg: ModelConfig) -> list[str]:
    """Differences between a weight file and the network a config describes.

    An empty list means ``strict=True`` loading will succeed.
    """
    expected = {k: tuple(v.shape) for k, v in build_network(cfg).state_dict().items()}
    found = dict(describe_checkpoint(path))
    problems: list[str] = []
    for key in expected.keys() - found.keys():
        problems.append(f"missing from checkpoint: {key} {expected[key]}")
    for key in found.keys() - expected.keys():
        problems.append(f"not in the configured network: {key} {found[key]}")
    for key in expected.keys() & found.keys():
        if expected[key] != found[key]:
            problems.append(f"shape differs for {key}: config {expected[key]}, file {found[key]}")
    return sorted(problems)
