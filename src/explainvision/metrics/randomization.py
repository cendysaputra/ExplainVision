"""Cascading model-parameter randomization (Adebayo et al., 2018).

Starting from the trained network, the stages named in the model config are
reinitialized one after another, from the top of the network downward, and
each stage stays random once it has been reset. After every step the same
explainer recomputes the heatmap, and the map is compared with the trained
map by the Spearman rank correlation of the two flattened arrays.

A method whose maps barely change while the weights are destroyed does not
depend on the model. No pass threshold is set here: the curve of
correlations and the saved map pairs are the result.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field

import numpy as np
import torch
from scipy.stats import spearmanr
from torch import nn

from explainvision.explainers.base import Explainer
from explainvision.models.layers import get_module


@dataclass(frozen=True)
class StageResult:
    """The map after one more stage was reinitialized."""

    stage: str
    spearman: float
    heatmap: np.ndarray

    @property
    def constant(self) -> bool:
        """True when the randomized map is flat, so no rank correlation exists."""
        return math.isnan(self.spearman)


@dataclass
class RandomizationResult:
    method: str
    class_index: int
    seed: int
    trained: np.ndarray
    stages: list[StageResult] = field(default_factory=list)

    def correlations(self) -> list[float | None]:
        """Spearman values in cascade order, ``None`` where a map was flat."""
        return [None if s.constant else s.spearman for s in self.stages]


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    """Rank correlation of two maps; NaN when either map is constant."""
    x = np.asarray(a, dtype=np.float64).ravel()
    y = np.asarray(b, dtype=np.float64).ravel()
    if x.shape != y.shape:
        raise ValueError(f"maps of different sizes: {a.shape} and {b.shape}")
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return float("nan")
    return float(spearmanr(x, y).statistic)


def reinitialize(module: nn.Module) -> int:
    """Call ``reset_parameters`` on every submodule that has one.

    Returns how many submodules were reset, so a stage that names a module
    without parameters is caught instead of silently doing nothing.
    """
    count = 0
    for sub in module.modules():
        reset = getattr(sub, "reset_parameters", None)
        if callable(reset):
            reset()
            count += 1
    return count


def cascade(
    model: nn.Module, stages: Sequence[str], seed: int = 0
) -> Iterator[tuple[str, nn.Module]]:
    """Yield ``(stage, model)`` with that stage and every earlier one random.

    The trained ``model`` is deep-copied once and never modified. Each stage is
    reset under its own seed, ``seed + position``, so a run can be repeated.
    """
    if not stages:
        raise ValueError("the model config lists no randomization stages")
    randomized = copy.deepcopy(model)
    for position, stage in enumerate(stages):
        module = get_module(randomized, stage)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed + position)
            if reinitialize(module) == 0:
                raise ValueError(f"stage {stage!r} has no parameters to reinitialize")
        randomized.eval()
        yield stage, randomized


def randomization_test(
    model: nn.Module,
    batch: torch.Tensor,
    explainer: Explainer,
    class_index: int,
    stages: Sequence[str],
    *,
    layer: str | None = None,
    seed: int = 0,
) -> RandomizationResult:
    """Run the cascade for one image and one method."""
    trained = explainer.explain(model, batch, class_index, layer).heatmap
    result = RandomizationResult(
        method=explainer.name, class_index=int(class_index), seed=seed, trained=trained
    )
    for stage, randomized in cascade(model, stages, seed):
        heatmap = explainer.explain(randomized, batch, class_index, layer).heatmap
        result.stages.append(StageResult(stage, spearman(trained, heatmap), heatmap))
    return result
