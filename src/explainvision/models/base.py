"""What every model loader returns."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from explainvision.config import ModelConfig
from explainvision.utils.preprocess import Preprocessor


class CheckpointMissingError(FileNotFoundError):
    """The config names a checkpoint that is not on disk (or names none)."""


@dataclass
class LoadedModel:
    """A network in eval mode, with the preprocessing and labels that belong to it."""

    model: nn.Module
    preprocessor: Preprocessor
    labels: list[str]
    config: ModelConfig
    #: A short string that names the exact weights, shown in the app footer and
    #: copied into every run's metrics.
    checkpoint_id: str

    @property
    def num_classes(self) -> int:
        return len(self.labels)

    @property
    def device(self) -> torch.device:
        return next(self.model.parameters()).device

    def to(self, device: str | torch.device) -> LoadedModel:
        self.model.to(device)
        return self
