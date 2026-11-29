"""Small statistics used in the study analysis."""

import itertools
import math
from collections.abc import Sequence

import numpy as np

MAX_EXACT = 10


def mean_std(values: Sequence[float]) -> tuple[float, float | None]:
    """Return the mean and the sample standard deviation (None for a single value)."""
    if not values:
        raise ValueError("no values")
    spread = float(np.std(values, ddof=1)) if len(values) > 1 else None
    return float(np.mean(values)), spread


def pooled_std(deviations: Sequence[float]) -> float:
    """Pool standard deviations of groups of equal size."""
    return math.sqrt(sum(d * d for d in deviations) / len(deviations))


def spearman(x: Sequence[float], y: Sequence[float]) -> float:
    """Spearman's rank correlation, with average ranks for ties."""
    if len(x) != len(y) or len(x) < 2:
        raise ValueError("need two sequences of one length, at least 2")
    ranks = [_ranks(values) for values in (x, y)]
    if any(np.ptp(r) == 0 for r in ranks):
        raise ValueError("a constant sequence has no rank correlation")
    return float(np.corrcoef(ranks[0], ranks[1])[0, 1])


def spearman_p_value(x: Sequence[float], y: Sequence[float]) -> float:
    """Two-sided exact permutation p-value of the rank correlation."""
    if len(x) > MAX_EXACT:
        raise ValueError(f"the exact test enumerates all orders; use at most {MAX_EXACT} values")
    observed = abs(spearman(x, y))
    results = [abs(spearman(x, order)) for order in itertools.permutations(y)]
    # The tolerance keeps orders that tie with the observed value despite rounding.
    return sum(value >= observed - 1e-12 for value in results) / len(results)


def _ranks(values: Sequence[float]) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    _, inverse, counts = np.unique(array, return_inverse=True, return_counts=True)
    # The average of the ranks that a group of equal values occupies.
    last = np.cumsum(counts)
    return (last - (counts - 1) / 2)[inverse]
