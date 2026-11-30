"""Tests for src/stats_tests.py."""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import kruskal, norm, rankdata

from src.stats_tests import (
    dunn_test,
    epsilon_squared,
    holm,
    kruskal_h,
    median_diff_ci,
    strata_table,
    stratified_permutation,
)


def _no_tie_sample(seed=0, n=90, groups=3):
    """Distinct values, so scipy's tie correction cannot diverge from ours."""
    rng = np.random.default_rng(seed)
    y = rng.permutation(np.arange(n, dtype=float))
    labels = np.tile(np.arange(groups), n // groups)
    return y, labels


def test_kruskal_h_matches_scipy():
    y, labels = _no_tie_sample()
    ours = kruskal_h(rankdata(y), labels)
    reference = kruskal(*[y[labels == c] for c in np.unique(labels)]).statistic
    assert ours == pytest.approx(reference)


def test_epsilon_squared_matches_scipy_h():
    y, labels = _no_tie_sample(seed=3)
    reference = kruskal(*[y[labels == c] for c in np.unique(labels)]).statistic
    assert epsilon_squared(reference, len(y)) == pytest.approx(reference / (len(y) - 1))


def test_stratified_permutation_statistic_matches_scipy():
    y, labels = _no_tie_sample(seed=5, n=120, groups=3)
    strata = np.repeat([0, 1], 60)
    observed, p = stratified_permutation(y, labels, strata, n_perm=50, seed=0)

    reference = sum(
        kruskal(*[y[(strata == s) & (labels == c)] for c in np.unique(labels[strata == s])]).statistic
        for s in np.unique(strata)
    )
    assert observed == pytest.approx(reference)
    # p can never be smaller than its floor of 1 / (n_perm + 1)
    assert p == pytest.approx(max(p, 1 / 51))
