import numpy as np
import pytest

from explainvision.metrics.concentration import concentration, gini, normalized_entropy


def test_a_flat_map_is_not_concentrated():
    flat = np.ones((10, 10))
    assert gini(flat) == pytest.approx(0.0)
    assert normalized_entropy(flat) == pytest.approx(1.0)
    assert concentration(flat).top_mass == pytest.approx(0.1)


def test_a_single_peak_is_fully_concentrated():
    peak = np.zeros((10, 10))
    peak[3, 4] = 1.0
    c = concentration(peak)
    assert c.gini == pytest.approx(0.99)
    assert c.entropy == pytest.approx(0.0)
    assert c.top_mass == pytest.approx(1.0)


def test_an_empty_map_has_defined_values():
    c = concentration(np.zeros((4, 4)))
    assert c.to_dict() == {"gini": 0.0, "entropy": 1.0, "top10_mass": 0.1}


def test_gini_refuses_negative_values():
    with pytest.raises(ValueError, match="non-negative"):
        gini(np.array([-1.0, 1.0]))


def test_a_peaked_map_ranks_between_flat_and_single_pixel():
    rng = np.random.default_rng(0)
    peaked = rng.random((16, 16)) ** 6
    c = concentration(peaked)
    assert 0.0 < c.gini < 0.99
    assert 0.0 < c.entropy < 1.0
