import itertools
import math

import numpy as np
import pytest

from nmt.stats import mean_std, pooled_std, spearman, spearman_p_value


def test_mean_and_sample_standard_deviation() -> None:
    assert mean_std([1.0, 2.0, 4.0]) == pytest.approx((7 / 3, math.sqrt(7 / 3)))
    assert mean_std([5.0]) == (5.0, None)


def test_no_values_have_no_mean() -> None:
    with pytest.raises(ValueError):
        mean_std([])


def test_pooled_standard_deviation() -> None:
    assert pooled_std([3.0, 4.0]) == pytest.approx(math.sqrt(12.5))


@pytest.mark.parametrize(
    ("x", "y", "rho"),
    [
        ([1, 2, 3, 4], [10, 20, 30, 40], 1.0),
        ([1, 2, 3, 4], [9, 4, 2, 1], -1.0),
        # Ranks 1..5 against 2,1,4,3,5: 1 - 6 * 4 / (5 * 24).
        ([1, 2, 3, 4, 5], [2, 1, 4, 3, 5], 0.8),
    ],
)
def test_spearman_correlates_ranks(x: list, y: list, rho: float) -> None:
    assert spearman(x, y) == pytest.approx(rho)


def test_ties_share_their_average_rank() -> None:
    # Ranks of x: 1.5, 1.5, 3, 4.
    expected = np.corrcoef([1.5, 1.5, 3, 4], [1, 2, 3, 4])[0, 1]

    assert spearman([7, 7, 8, 9], [1, 2, 3, 4]) == pytest.approx(expected)


@pytest.mark.parametrize(("x", "y"), [([1, 2], [1]), ([1], [1]), ([1, 1, 1], [1, 2, 3])])
def test_undefined_correlations_are_errors(x: list, y: list) -> None:
    with pytest.raises(ValueError):
        spearman(x, y)


def test_the_p_value_counts_all_orderings() -> None:
    values = [1.0, 2, 3, 4, 5, 6]

    # Only the identical and the reversed order reach |rho| = 1, out of 720.
    assert spearman_p_value(values, values) == pytest.approx(2 / 720)


def test_the_p_value_matches_a_direct_enumeration() -> None:
    x, y = [3.0, 1, 4, 1, 5], [2.0, 7, 1, 8, 2]
    observed = abs(spearman(x, y))
    extreme = [abs(spearman(x, list(p))) >= observed - 1e-12 for p in itertools.permutations(y)]

    assert spearman_p_value(x, y) == pytest.approx(sum(extreme) / len(extreme))


def test_long_inputs_are_refused_for_the_exact_test() -> None:
    with pytest.raises(ValueError, match="exact"):
        spearman_p_value(list(range(11)), list(range(11)))
