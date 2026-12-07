import numpy as np
import pytest

from explainvision.utils.overlay import colorize, overlay, show_grid


def test_colorize_gives_rgb_bytes():
    out = colorize(np.linspace(0, 1, 12).reshape(3, 4))
    assert out.shape == (3, 4, 3)
    assert out.dtype == np.uint8
    assert not np.array_equal(out[0, 0], out[-1, -1])


def test_unknown_colormap():
    with pytest.raises(ValueError, match="colormap"):
        colorize(np.zeros((2, 2)), "not-a-map")


def test_overlay_alpha_zero_is_the_image():
    image = np.full((4, 4, 3), 90, dtype=np.uint8)
    assert np.array_equal(overlay(image, np.ones((4, 4)), alpha=0.0), image)


def test_overlay_alpha_one_is_the_heatmap():
    heat = np.random.default_rng(0).random((4, 4))
    assert np.array_equal(overlay(np.zeros((4, 4, 3), np.uint8), heat, alpha=1.0), colorize(heat))


def test_overlay_refuses_a_mismatched_heatmap():
    with pytest.raises(ValueError, match="model input"):
        overlay(np.zeros((8, 8, 3), np.uint8), np.zeros((4, 4)))


def test_grid_keeps_cells_as_blocks():
    raw = np.array([[0.0, 1.0], [1.0, 0.0]])
    out = show_grid(raw, (8, 8))
    assert out.shape == (8, 8, 3)
    assert np.array_equal(out[0, 0], out[3, 3])
    assert not np.array_equal(out[0, 0], out[0, 4])


def test_grid_of_a_constant_map_is_flat():
    out = show_grid(np.full((3, 3), 5.0), (6, 6))
    assert (out == out[0, 0]).all()
