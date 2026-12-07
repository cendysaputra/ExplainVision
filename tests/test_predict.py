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


LABELS = ["tabby", "tiger cat", "Persian cat", "dog", "dog"]


def test_resolve_class_takes_an_index_or_an_exact_name():
    from explainvision.predict import resolve_class

    assert resolve_class(LABELS, 2) == 2
    assert resolve_class(LABELS, "1") == 1
    assert resolve_class(LABELS, "Tabby") == 0
    assert resolve_class(LABELS, " persian CAT ") == 2


@pytest.mark.parametrize(
    ("value", "message"),
    [
        ("5", "outside"),
        ("-1", "outside"),
        ("cat", "close: 1 'tiger cat', 2 'Persian cat'"),
        ("zebra", "no class is called 'zebra'"),
        ("dog", "names 2 classes"),
    ],
)
def test_resolve_class_refuses_what_it_cannot_settle(value, message):
    from explainvision.predict import resolve_class

    with pytest.raises(ValueError, match=message):
        resolve_class(LABELS, value)


def test_find_labels_matches_part_of_a_name_ignoring_case():
    from explainvision.predict import find_labels

    assert find_labels(LABELS, "CAT") == [(1, "tiger cat"), (2, "Persian cat")]
    with pytest.raises(ValueError):
        find_labels(LABELS, "  ")
