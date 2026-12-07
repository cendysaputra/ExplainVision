import math

import numpy as np
import pytest
import torch

from explainvision.explainers import build_explainer
from explainvision.metrics.randomization import (
    cascade,
    randomization_test,
    reinitialize,
    spearman,
)
from helpers import tiny_batch, tiny_model

STAGES = ["fc", "features.2", "features.0"]


def test_spearman_of_identical_and_reversed_maps():
    a = np.arange(16, dtype=float).reshape(4, 4)
    assert spearman(a, a) == pytest.approx(1.0)
    assert spearman(a, -a) == pytest.approx(-1.0)


def test_spearman_is_nan_for_a_flat_map_and_rejects_mismatched_sizes():
    assert math.isnan(spearman(np.zeros((4, 4)), np.arange(16.0).reshape(4, 4)))
    with pytest.raises(ValueError):
        spearman(np.zeros((4, 4)), np.zeros((2, 2)))


def test_reinitialize_counts_reset_modules():
    model = tiny_model()
    assert reinitialize(model.features) == 2
    assert reinitialize(torch.nn.ReLU()) == 0


def test_cascade_is_cumulative_and_leaves_the_trained_model_alone():
    model = tiny_model()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    seen = []
    for stage, randomized in cascade(model, STAGES, seed=1):
        seen.append(stage)
        if stage == "features.2":
            assert not torch.equal(randomized.fc.weight, before["fc.weight"])
            assert torch.equal(randomized.features[0].weight, before["features.0.weight"])
    assert seen == STAGES
    for key, value in model.state_dict().items():
        assert torch.equal(value, before[key])


def test_cascade_is_repeatable_with_the_same_seed():
    model = tiny_model()
    first = [m.fc.weight.clone() for _, m in cascade(model, STAGES[:1], seed=3)]
    second = [m.fc.weight.clone() for _, m in cascade(model, STAGES[:1], seed=3)]
    assert torch.equal(first[0], second[0])


def test_cascade_rejects_empty_and_parameterless_stages():
    model = tiny_model()
    with pytest.raises(ValueError, match="no randomization stages"):
        next(cascade(model, []))
    with pytest.raises(ValueError, match="no parameters"):
        next(cascade(model, ["features.1"]))


def test_randomization_test_records_one_result_per_stage():
    model = tiny_model()
    result = randomization_test(model, tiny_batch(), build_explainer("saliency"), 0, STAGES, seed=0)
    assert result.method == "saliency"
    assert [s.stage for s in result.stages] == STAGES
    assert result.trained.shape == (16, 16)
    assert len(result.correlations()) == 3
    for value in result.correlations():
        assert value is None or -1.0 <= value <= 1.0
