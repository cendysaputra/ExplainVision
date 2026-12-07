"""Tiny networks for tests. Nothing here downloads weights."""

from __future__ import annotations

import torch
from torch import nn


class TinyCNN(nn.Module):
    """Two conv layers on a 16x16 input, then a linear head over 3 classes."""

    def __init__(self, num_classes: int = 3) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 4, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(4, 8, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(8, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(torch.flatten(self.pool(self.features(x)), 1))


def tiny_model(seed: int = 0) -> TinyCNN:
    torch.manual_seed(seed)
    return TinyCNN().eval()


def tiny_batch(seed: int = 0, size: int = 16) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(1, 3, size, size, generator=generator)


def tiny_loaded(seed: int = 0):
    """A :class:`LoadedModel` around :class:`TinyCNN`, with three labels."""
    from explainvision.config import ModelConfig
    from explainvision.models.base import LoadedModel
    from explainvision.utils.preprocess import from_config

    cfg = ModelConfig.from_dict(
        {
            "name": "tiny",
            "family": "torchvision",
            "constructor": "resnet18",
            "weights": "ResNet18_Weights.IMAGENET1K_V1",
            "target_layer": "features.3",
            "randomization_stages": ["fc", "features.2", "features.0"],
        }
    )
    return LoadedModel(
        model=tiny_model(seed),
        preprocessor=from_config({"size": 16, "mean": [0.5] * 3, "std": [0.5] * 3}),
        labels=["cat", "dog", "bird"],
        config=cfg,
        checkpoint_id="tiny",
    )


class BrightnessCNN(nn.Module):
    """A hand-set network whose class 0 logit grows with image brightness.

    The conv averages the three channels, so its feature map is bright where
    the image is bright; class 0 has positive weight on that channel and
    class 1 negative. Grad-CAM for class 0 must therefore land on bright
    regions.
    """

    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(nn.Conv2d(3, 2, kernel_size=3, padding=1), nn.ReLU())
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(2, 2)
        with torch.no_grad():
            self.features[0].weight.zero_()
            self.features[0].weight[0, :, 1, 1] = 1.0 / 3.0
            self.features[0].weight[1, :, :, :] = 0.01
            self.features[0].bias.zero_()
            self.fc.weight.copy_(torch.tensor([[4.0, 0.0], [-4.0, 0.0]]))
            self.fc.bias.zero_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(torch.flatten(self.pool(self.features(x)), 1))


def bright_square_batch(size: int = 32, side: str = "left") -> torch.Tensor:
    """A black image with a white square on one side."""
    batch = torch.zeros(1, 3, size, size)
    lo, hi = size // 8, size // 8 + size // 4
    if side == "left":
        batch[:, :, size // 2 - size // 8 : size // 2 + size // 8, lo:hi] = 1.0
    else:
        batch[:, :, size // 2 - size // 8 : size // 2 + size // 8, size - hi : size - lo] = 1.0
    return batch
