import numpy as np
import pytest

from explainvision.utils.overlay import colorize, mask_edges, outline, overlay, show_grid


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


def _square(size=8, lo=2, hi=6):
    mask = np.zeros((size, size), dtype=bool)
    mask[lo:hi, lo:hi] = True
    return mask


def test_mask_edges_keep_the_border_of_a_square_and_drop_its_inside():
    edges = mask_edges(_square())
    assert edges[2, 2] and edges[2, 4] and edges[5, 5]
    assert not edges[3, 3] and not edges[4, 4]
    assert not edges[0, 0]
    assert edges.sum() == 12


def test_a_wider_edge_reaches_further_in():
    assert mask_edges(_square(), width=2).sum() == 16
    with pytest.raises(ValueError):
        mask_edges(_square(), width=0)


def test_a_mask_touching_the_image_border_is_not_outlined_along_it():
    mask = np.zeros((6, 6), dtype=bool)
    mask[:, :3] = True
    edges = mask_edges(mask)
    assert edges[:, 2].all()
    assert not edges[:, 0].any()


def test_outline_paints_only_the_edge_and_leaves_the_input_alone():
    image = np.zeros((8, 8, 3), dtype=np.uint8)
    drawn = outline(image, _square(), color=(255, 0, 0))
    assert drawn[2, 2].tolist() == [255, 0, 0]
    assert drawn[3, 3].tolist() == [0, 0, 0]
    assert image.max() == 0


def test_outline_refuses_a_mismatched_mask():
    with pytest.raises(ValueError, match="mask"):
        outline(np.zeros((8, 8, 3), dtype=np.uint8), np.zeros((4, 4), dtype=bool))
