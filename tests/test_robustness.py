import numpy as np
import pytest
import torch

from explainvision.explainers import build_explainer
from explainvision.metrics.robustness import (
    SensitivityResult,
    max_sensitivity,
    noisy_copies,
    relative_change,
)
from helpers import tiny_batch, tiny_model


def test_relative_change_is_zero_for_the_same_map_and_scales_with_the_reference():
    a = np.arange(16, dtype=float).reshape(4, 4)
    assert relative_change(a, a) == 0.0
    assert relative_change(a, 2 * a) == pytest.approx(1.0)


def test_relative_change_falls_back_to_the_plain_norm_for_a_zero_reference():
    assert relative_change(np.zeros((2, 2)), np.ones((2, 2))) == pytest.approx(2.0)
    with pytest.raises(ValueError, match="different sizes"):
        relative_change(np.zeros((2, 2)), np.zeros((3, 3)))


def test_noisy_copies_stay_within_the_radius_and_repeat_with_the_seed():
    batch = tiny_batch()
    radius = 0.1
    bound = radius * float(batch.std()) + 1e-6
    first = noisy_copies(batch, radius, samples=3, seed=4)
    second = noisy_copies(batch, radius, samples=3, seed=4)
    assert len(first) == 3
    for a, b in zip(first, second, strict=True):
        assert torch.equal(a, b)
        assert float((a - batch).abs().max()) <= bound
    assert not torch.equal(first[0], first[1])


def test_zero_radius_gives_exact_copies():
    batch = tiny_batch()
    for copy in noisy_copies(batch, 0.0, samples=2):
        assert torch.equal(copy, batch)


@pytest.mark.parametrize(("radius", "samples"), [(-0.1, 1), (0.1, 0)])
def test_noisy_copies_reject_a_negative_radius_or_no_samples(radius, samples):
    with pytest.raises(ValueError):
        noisy_copies(tiny_batch(), radius, samples)


def test_a_deterministic_method_has_no_sensitivity_without_noise():
    result = max_sensitivity(
        tiny_model(), build_explainer("gradcam"), tiny_batch(), 1, layer="features.2", radius=0.0
    )
    assert isinstance(result, SensitivityResult)
    assert result.max_change == pytest.approx(0.0, abs=1e-6)
    assert result.mean_change == pytest.approx(0.0, abs=1e-6)


def test_sensitivity_grows_with_the_radius():
    model, batch = tiny_model(), tiny_batch()
    explainer = build_explainer("saliency")
    small = max_sensitivity(model, explainer, batch, 0, radius=0.01, samples=4, seed=1)
    large = max_sensitivity(model, explainer, batch, 0, radius=1.0, samples=4, seed=1)
    assert 0 <= small.max_change < large.max_change
    assert small.mean_change <= small.max_change


def test_result_serializes_every_setting():
    result = max_sensitivity(
        tiny_model(), build_explainer("saliency"), tiny_batch(), 2, samples=2, seed=7
    )
    data = result.to_dict()
    assert data["method"] == "saliency"
    assert data["class_index"] == 2
    assert data["samples"] == 2
    assert data["seed"] == 7
    assert set(data) >= {"radius", "max_change", "mean_change"}
