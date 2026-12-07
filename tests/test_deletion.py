import numpy as np
import pytest
import torch

from explainvision.metrics.deletion import (
    area_under,
    deletion_curve,
    fraction_grid,
    gaussian_blur,
    insertion_curve,
    pixel_order,
)
from helpers import BrightnessCNN, bright_square_batch


def _square_heatmap(batch: torch.Tensor) -> np.ndarray:
    return batch[0, 0].numpy().astype(np.float64)


def test_area_under_known_shapes():
    x = np.linspace(0, 1, 5)
    assert area_under(x, np.ones(5)) == pytest.approx(1.0)
    assert area_under(x, x) == pytest.approx(0.5)
    with pytest.raises(ValueError):
        area_under(x, np.ones(4))
    with pytest.raises(ValueError):
        area_under(np.array([0.0]), np.array([1.0]))


def test_fraction_grid_has_steps_plus_one_points():
    grid = fraction_grid(20)
    assert len(grid) == 21
    assert grid[0] == 0.0 and grid[-1] == 1.0
    with pytest.raises(ValueError):
        fraction_grid(0)


def test_pixel_order_is_descending_and_stable():
    heat = np.array([[0.1, 0.9], [0.9, 0.5]])
    assert pixel_order(heat).tolist() == [1, 2, 3, 0]


def test_gaussian_blur_keeps_shape_and_rejects_even_kernels():
    batch = bright_square_batch(16)
    blurred = gaussian_blur(batch, 5, 1.5)
    assert blurred.shape == batch.shape
    assert blurred.max() < batch.max()
    with pytest.raises(ValueError):
        gaussian_blur(batch, 4, 1.0)


def test_deletion_falls_faster_when_the_heatmap_points_at_the_evidence():
    model = BrightnessCNN().eval()
    batch = bright_square_batch(32)
    good = _square_heatmap(batch)
    bad = 1.0 - good
    good_curve = deletion_curve(model, batch, good, 0, steps=10)
    bad_curve = deletion_curve(model, batch, bad, 0, steps=10)
    assert good_curve.kind == "deletion"
    assert good_curve.probabilities[0] == pytest.approx(bad_curve.probabilities[0])
    assert good_curve.auc < bad_curve.auc


def test_insertion_rises_faster_when_the_heatmap_points_at_the_evidence():
    model = BrightnessCNN().eval()
    batch = bright_square_batch(32)
    good = _square_heatmap(batch)
    good_curve = insertion_curve(model, batch, good, 0, steps=10, blur_kernel=5, blur_sigma=1.5)
    bad_curve = insertion_curve(
        model, batch, 1.0 - good, 0, steps=10, blur_kernel=5, blur_sigma=1.5
    )
    with torch.no_grad():
        full = torch.softmax(model(batch), dim=1)[0, 0].item()
    assert good_curve.probabilities[-1] == pytest.approx(full, rel=1e-5)
    assert good_curve.auc > bad_curve.auc


def test_heatmap_shape_must_match_input():
    model = BrightnessCNN().eval()
    with pytest.raises(ValueError, match="does not match"):
        deletion_curve(model, bright_square_batch(32), np.zeros((8, 8)), 0)


def test_curves_move_the_batch_to_the_model_device():
    model = BrightnessCNN().eval()
    batch = bright_square_batch(16).to(torch.float32)
    curve = deletion_curve(model, batch, _square_heatmap(batch), 0, steps=2)
    assert curve.probabilities.shape == (3,)
