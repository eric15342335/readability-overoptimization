"""Cohen's kappa, raw agreement and their bootstrap intervals over the three verdict classes.

``scripts/human_labels.py`` uses them to compare the human labels with the judges.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray

BOOTSTRAP_RESAMPLES = 2000

# The three verdict classes, in the order "trained better" > "tie" > "reference better". The
# linear-weighted kappa uses this order, so a trained-versus-reference disagreement counts twice as
# much as a disagreement with a tie.
CLASSES = ("trained", "tie", "reference")


def cohen_kappa(
    first: NDArray[np.int_], second: NDArray[np.int_], *, linear: bool = False
) -> float:
    """Return Cohen's kappa between two label arrays coded 0, 1 and 2 in ``CLASSES`` order.

    With ``linear=True`` the kappa is linearly weighted: a disagreement between classes i and j
    costs |i - j| / 2. The result is NaN when there are no items or when the expected
    disagreement is zero (for example, when both raters always give the same single class).
    """
    size = len(CLASSES)
    if first.size == 0:
        return math.nan
    observed = np.zeros((size, size))
    np.add.at(observed, (first, second), 1.0)
    observed /= observed.sum()
    expected = np.outer(observed.sum(axis=1), observed.sum(axis=0))
    index = np.arange(size)
    distance = np.abs(index[:, None] - index[None, :]).astype(float)
    cost = distance / (size - 1) if linear else (distance > 0).astype(float)
    expected_cost = float((cost * expected).sum())
    if expected_cost <= 1e-12:
        return math.nan
    return 1.0 - float((cost * observed).sum()) / expected_cost


def agreement(first: NDArray[np.int_], second: NDArray[np.int_]) -> float:
    """Return the share of items on which the two label arrays agree, or NaN with no items."""
    return float(np.mean(first == second)) if first.size else math.nan


Statistic = Callable[[NDArray[np.int_], NDArray[np.int_]], float]


def bootstrap_ci(
    first: NDArray[np.int_],
    second: NDArray[np.int_],
    statistic: Statistic,
    seed: int,
    resamples: int = BOOTSTRAP_RESAMPLES,
) -> tuple[float, float]:
    """Return the 95% percentile bootstrap interval of a statistic over resampled items."""
    if first.size == 0:
        return math.nan, math.nan
    rng = np.random.default_rng(seed)
    values = np.empty(resamples)
    for i in range(resamples):
        draw = rng.integers(0, first.size, first.size)
        values[i] = statistic(first[draw], second[draw])
    if np.isnan(values).all():
        return math.nan, math.nan
    low, high = np.nanpercentile(values, [2.5, 97.5])
    return float(low), float(high)
