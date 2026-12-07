import pytest

from explainvision.metrics.stats import bootstrap_ci, paired_wins


def test_bootstrap_interval_brackets_the_mean_and_repeats_with_the_seed():
    values = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
    low, high = bootstrap_ci(values, seed=3)
    assert low < sum(values) / len(values) < high
    assert bootstrap_ci(values, seed=3) == (low, high)


def test_constant_values_give_a_zero_width_interval():
    assert bootstrap_ci([0.4, 0.4, 0.4]) == pytest.approx((0.4, 0.4))


def test_too_few_values_give_no_interval():
    assert bootstrap_ci([0.3]) is None
    assert bootstrap_ci([]) is None


def test_a_bad_level_is_refused():
    with pytest.raises(ValueError, match="level"):
        bootstrap_ci([0.1, 0.2], level=1.5)


def test_paired_wins_counts_each_side_and_ties():
    wins = paired_wins([0.1, 0.5, 0.3], [0.2, 0.4, 0.3], lower_is_better=True)
    assert wins == {"images": 3, "first_better": 1, "second_better": 1, "ties": 1}
    flipped = paired_wins([0.1, 0.5, 0.3], [0.2, 0.4, 0.3], lower_is_better=False)
    assert flipped["first_better"] == 1 and flipped["second_better"] == 1


def test_paired_wins_needs_the_same_images():
    with pytest.raises(ValueError, match="same images"):
        paired_wins([0.1], [0.1, 0.2], lower_is_better=True)
