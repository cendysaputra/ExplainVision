"""The classification path: forward pass and top-k classes."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from explainvision.models.base import LoadedModel


@dataclass(frozen=True)
class Prediction:
    """One class in the top-k list.

    ``probability`` is a softmax over the loaded model's own label set, so it
    is a score inside that label set, not a calibrated chance.
    """

    index: int
    label: str
    probability: float
    logit: float


def logits(loaded: LoadedModel, batch: torch.Tensor) -> torch.Tensor:
    """Class logits for a ``(1, 3, H, W)`` batch, without gradients."""
    with torch.no_grad():
        out = loaded.model(batch.to(loaded.device))
    if out.ndim != 2 or out.shape[1] != loaded.num_classes:
        raise ValueError(
            f"the model returned shape {tuple(out.shape)}, "
            f"expected (batch, {loaded.num_classes}) for its {loaded.num_classes} labels"
        )
    return out


def top_k(loaded: LoadedModel, batch: torch.Tensor, k: int = 5) -> list[Prediction]:
    """The ``k`` most likely classes of the first image in ``batch``."""
    if not 1 <= k <= loaded.num_classes:
        raise ValueError(f"k must be between 1 and {loaded.num_classes}, got {k}")
    out = logits(loaded, batch)[0]
    probabilities = torch.softmax(out, dim=0)
    values, indices = torch.topk(probabilities, k)
    return [
        Prediction(
            index=int(i),
            label=loaded.labels[int(i)],
            probability=float(p),
            logit=float(out[int(i)]),
        )
        for p, i in zip(values, indices, strict=True)
    ]
