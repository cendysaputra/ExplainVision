import numpy as np
import pytest
import torch
from PIL import Image

from explainvision.utils.preprocess import from_config, from_torchvision_weights

CIFAR = {
    "size": 32,
    "mean": [0.4914, 0.4822, 0.4465],
    "std": [0.2470, 0.2435, 0.2616],
}


def test_config_recipe_gives_a_normalized_batch():
    pre = from_config(CIFAR, name="cifar")
    batch = pre(Image.new("RGB", (100, 60), (128, 64, 32)))
    assert batch.shape == (1, 3, 32, 32)
    assert pre.input_size == (32, 32)


def test_display_undoes_the_normalization():
    pre = from_config(CIFAR)
    image = Image.new("RGB", (32, 32), (200, 100, 50))
    shown = pre.to_display(pre(image))
    assert shown.shape == (32, 32, 3)
    assert np.abs(shown.astype(int) - np.array([200, 100, 50])).max() <= 1


def test_center_crop_keeps_the_middle():
    pre = from_config({**CIFAR, "center_crop": True})
    image = Image.new("RGB", (96, 32), (0, 0, 0))
    image.paste((255, 255, 255), (32, 0, 64, 32))
    shown = pre.to_display(pre(image))
    assert shown.mean() > 250


def test_recipe_needs_three_channel_statistics():
    with pytest.raises(ValueError, match="three values"):
        from_config({**CIFAR, "mean": [0.5]})


def test_torchvision_weights_transforms_are_used_verbatim():
    from torchvision.models import ResNet50_Weights

    weights = ResNet50_Weights.IMAGENET1K_V2
    pre = from_torchvision_weights(weights)
    image = Image.fromarray(
        np.random.default_rng(0).integers(0, 255, (300, 260, 3), dtype=np.uint8)
    )
    expected = weights.transforms()(image).unsqueeze(0)
    assert torch.equal(pre(image), expected)
    assert pre.input_size == (224, 224)
    assert pre.mean == pytest.approx((0.485, 0.456, 0.406))
