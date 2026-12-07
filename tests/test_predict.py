import pytest
import torch

from explainvision.predict import top_k
from helpers import tiny_batch, tiny_loaded


def test_top_k_is_sorted_and_labelled():
    preds = top_k(tiny_loaded(), tiny_batch(), k=3)
    probabilities = [p.probability for p in preds]
    assert probabilities == sorted(probabilities, reverse=True)
    assert sum(probabilities) == pytest.approx(1.0, abs=1e-5)
    assert {p.label for p in preds} == {"cat", "dog", "bird"}


@pytest.mark.parametrize("k", [0, 4])
def test_k_is_bounded_by_the_label_set(k):
    with pytest.raises(ValueError, match="between 1 and 3"):
        top_k(tiny_loaded(), tiny_batch(), k=k)


def test_logit_is_reported_beside_the_probability():
    loaded = tiny_loaded()
    best = top_k(loaded, tiny_batch(), k=1)[0]
    with torch.no_grad():
        expected = loaded.model(tiny_batch())[0, best.index].item()
    assert best.logit == pytest.approx(expected)
