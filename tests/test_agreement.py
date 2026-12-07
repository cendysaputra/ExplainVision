import math

import numpy as np
import pytest

from explainvision.metrics.agreement import pairwise_agreement, top_iou, top_mask


def test_top_mask_keeps_the_highest_fraction():
    heatmap = np.arange(10, dtype=np.float32).reshape(2, 5)
    mask = top_mask(heatmap, 0.2)
    assert mask.sum() == 2
    assert mask[1, 3] and mask[1, 4]


def test_top_mask_rejects_a_bad_fraction():
    with pytest.raises(ValueError, match="fraction"):
        top_mask(np.zeros((2, 2)), 0.0)


def test_identical_maps_agree_fully_and_opposite_maps_not_at_all():
    a = np.arange(100, dtype=np.float32).reshape(10, 10)
    assert top_iou(a, a, 0.1) == 1.0
    assert top_iou(a, -a, 0.1) == 0.0


def test_pairwise_agreement_covers_every_pair_once():
    rng = np.random.default_rng(0)
    maps = {name: rng.random((8, 8)) for name in ("a", "b", "c")}
    pairs = pairwise_agreement(maps)
    assert [(p.first, p.second) for p in pairs] == [("a", "b"), ("a", "c"), ("b", "c")]
    for pair in pairs:
        assert -1.0 <= pair.spearman <= 1.0
        assert 0.0 <= pair.top_iou <= 1.0


def test_a_flat_map_has_no_spearman_value():
    pair = pairwise_agreement({"flat": np.zeros((4, 4)), "ramp": np.arange(16.0).reshape(4, 4)})[0]
    assert math.isnan(pair.spearman)
    assert pair.to_dict()["spearman"] is None


def test_maps_of_different_sizes_are_refused():
    with pytest.raises(ValueError, match="different sizes"):
        top_iou(np.zeros((2, 2)), np.zeros((3, 3)))
