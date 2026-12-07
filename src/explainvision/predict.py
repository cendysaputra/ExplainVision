"""The classification path: forward pass and top-k classes."""

from __future__ import annotations

from collections.abc import Sequence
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


def find_labels(labels: Sequence[str], query: str) -> list[tuple[int, str]]:
    """``(index, label)`` pairs whose label contains ``query``, ignoring case."""
    needle = query.strip().casefold()
    if not needle:
        raise ValueError("the search text is empty")
    return [(i, label) for i, label in enumerate(labels) if needle in label.casefold()]


def resolve_class(labels: Sequence[str], value: str | int) -> int:
    """A class index from an index or a label name.

    A number is taken as an index. Text must match one label exactly, ignoring
    case; a text that only partly matches is refused with the candidates, so
    "cat" never silently becomes "tiger cat".
    """
    if isinstance(value, int) or str(value).strip().lstrip("-").isdigit():
        index = int(value)
        if not 0 <= index < len(labels):
            raise ValueError(f"class index {index} is outside 0..{len(labels) - 1}")
        return index
    name = str(value).strip().casefold()
    exact = [i for i, label in enumerate(labels) if label.casefold() == name]
    if len(exact) == 1:
        return exact[0]
    if len(exact) > 1:
        raise ValueError(f"{value!r} names {len(exact)} classes; give the index instead")
    close = find_labels(labels, str(value))
    if not close:
        raise ValueError(f"no class is called {value!r}")
    shown = ", ".join(f"{i} {label!r}" for i, label in close[:5])
    more = f" and {len(close) - 5} more" if len(close) > 5 else ""
    raise ValueError(f"no class is called exactly {value!r}; close: {shown}{more}")
