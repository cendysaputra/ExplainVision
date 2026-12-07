import numpy as np
import pytest

from explainvision.metrics.pointing import NOT_RUN, is_hit, peak, pointing_game


def _map_with_peak(row, col, size=8):
    heat = np.zeros((size, size))
    heat[row, col] = 1.0
    return heat


def _box(r0, r1, c0, c1, size=8):
    region = np.zeros((size, size), dtype=bool)
    region[r0:r1, c0:c1] = True
    return region


def test_peak_takes_the_first_maximum():
    heat = np.zeros((3, 3))
    heat[1, 2] = heat[2, 0] = 1.0
    assert peak(heat) == (1, 2)


def test_hit_and_miss():
    assert is_hit(_map_with_peak(2, 2), _box(1, 4, 1, 4))
    assert not is_hit(_map_with_peak(6, 6), _box(1, 4, 1, 4))


def test_tolerance_grows_the_region():
    heat = _map_with_peak(4, 2)
    region = _box(1, 4, 1, 4)
    assert not is_hit(heat, region)
    assert is_hit(heat, region, tolerance=1)
    with pytest.raises(ValueError):
        is_hit(heat, region, tolerance=-1)


def test_region_shape_must_match():
    with pytest.raises(ValueError):
        is_hit(np.zeros((8, 8)), np.zeros((4, 4), dtype=bool))


def test_score_counts_only_images_with_a_region():
    result = pointing_game(
        [
            (_map_with_peak(2, 2), _box(1, 4, 1, 4)),
            (_map_with_peak(7, 7), _box(1, 4, 1, 4)),
            (_map_with_peak(0, 0), None),
        ]
    )
    assert (result.hits, result.misses, result.skipped) == (1, 1, 1)
    assert result.score == pytest.approx(0.5)
    assert result.to_dict()["status"] == "ran"


def test_no_regions_means_not_run_and_no_score():
    result = pointing_game([(_map_with_peak(0, 0), None)])
    assert result.status == NOT_RUN
    assert result.score is None
    assert result.to_dict()["score"] is None
