"""Tests that download torchvision's pretrained ImageNet weights.

They run with ``pytest -m pretrained`` (a separate CI job), because the
download is large and needs the internet.
"""

import numpy as np
import pytest
import torch
from PIL import Image

from explainvision.config import load_config
from explainvision.models import load_model
from explainvision.predict import top_k

pytestmark = pytest.mark.pretrained


@pytest.mark.parametrize("name", ["resnet50", "efficientnet", "mobilenet_v3", "convnext"])
def test_pretrained_model_scores_an_image(name, configs_dir):
    loaded = load_model(load_config(configs_dir / f"{name}.yaml").model)
    assert "random init" not in loaded.checkpoint_id
    image = Image.fromarray(
        np.random.default_rng(0).integers(0, 255, (256, 256, 3), dtype=np.uint8)
    )
    batch = loaded.preprocessor(image)
    preds = top_k(loaded, batch, k=5)
    assert len(preds) == 5
    assert all(np.isfinite(p.logit) for p in preds)
    assert all(p.label in loaded.labels for p in preds)
    with torch.no_grad():
        assert torch.isfinite(loaded.model(batch)).all()
