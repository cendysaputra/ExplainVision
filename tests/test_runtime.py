import pytest

from explainvision.explainers import build_explainer
from explainvision.metrics.runtime import RuntimeResult, time_method
from helpers import tiny_batch, tiny_model


def test_time_method_measures_every_image_after_warmup():
    batches = [tiny_batch(seed=i) for i in range(3)]
    result = time_method(build_explainer("saliency"), tiny_model(), batches, [0, 1, 2], warmup=1)
    assert result.complete
    assert len(result.seconds) == 3
    assert all(s > 0 for s in result.seconds)
    data = result.to_dict()
    assert data["median_seconds"] == pytest.approx(result.median)
    assert data["spread_seconds"]["min"] <= data["median_seconds"] <= data["spread_seconds"]["max"]


def test_incomplete_and_empty_results():
    partial = RuntimeResult("gradcam", "cpu", 2, 4, [0.1, 0.2])
    assert not partial.complete
    empty = RuntimeResult("gradcam", "cpu", 2, 0, [])
    assert empty.median is None and empty.spread is None


def test_time_method_checks_its_arguments():
    explainer = build_explainer("saliency")
    with pytest.raises(ValueError):
        time_method(explainer, tiny_model(), [tiny_batch()], [0, 1])
    with pytest.raises(ValueError):
        time_method(explainer, tiny_model(), [tiny_batch()], [0], warmup=-1)
