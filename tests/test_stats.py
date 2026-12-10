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
    stratified_epsilon_squared,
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


def test_stratified_epsilon_squared_reaches_one_at_its_ceiling():
    # the best a stratum can do is n_s - 1, so the summed H is at most n - n_strata.
    # that perfect case has to score 1. if it scores 1 / n_strata instead, the summed
    # H is being averaged twice and every band below is out of reach.
    n, n_strata = 600, 6
    best_possible = n - n_strata
    assert stratified_epsilon_squared(best_possible, n, n_strata) == pytest.approx(1.0)


def test_stratified_epsilon_squared_is_the_mean_of_the_strata():
    # with strata of equal size the share explained inside strata is exactly the
    # average of what each stratum explains on its own
    y, labels = _no_tie_sample(seed=7, n=120, groups=3)
    strata = np.repeat([0, 1, 2, 3], 30)

    per_stratum = []
    for s in np.unique(strata):
        mask = strata == s
        h = kruskal_h(rankdata(y[mask]), labels[mask])
        per_stratum.append(epsilon_squared(h, mask.sum()))

    total, _ = stratified_permutation(y, labels, strata, n_perm=1, seed=0)
    ours = stratified_epsilon_squared(total, len(y), len(np.unique(strata)))
    assert ours == pytest.approx(np.mean(per_stratum))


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


def test_holm_matches_hand_computed():
    # no Holm implementation is installed, so the expected values are worked out by hand:
    # sorted p = .001 .004 .01 .2, multipliers 4 3 2 1, then made monotone non-decreasing
    p = np.array([0.01, 0.2, 0.001, 0.004])
    assert holm(p) == pytest.approx([0.02, 0.2, 0.004, 0.012])
    # a single test is left untouched
    assert holm(np.array([0.03])) == pytest.approx([0.03])
    # everything is capped at 1
    assert holm(np.array([0.6, 0.7])) == pytest.approx([1.0, 1.0])


def test_dunn_z_matches_manual_rank_formula():
    y, labels = _no_tie_sample(seed=11, n=60, groups=3)
    table = dunn_test(y, labels).set_index("comparison")

    ranks, n = rankdata(y), len(y)
    for a, b in ((0, 1), (0, 2), (1, 2)):
        ra, rb = ranks[labels == a], ranks[labels == b]
        se = np.sqrt(n * (n + 1) / 12 * (1 / len(ra) + 1 / len(rb)))
        z = (ra.mean() - rb.mean()) / se
        assert table.loc[f"C{a} vs C{b}", "statistic"] == pytest.approx(z)
        assert table.loc[f"C{a} vs C{b}", "p_raw"] == pytest.approx(2 * norm.sf(abs(z)))


def test_median_diff_ci_on_constant_samples():
    # every resample of a constant array has the same median, so the interval collapses
    lo, hi = median_diff_ci(np.full(40, 5.0), np.full(40, 1.0), n_boot=100, seed=0)
    assert lo == pytest.approx(4.0)
    assert hi == pytest.approx(4.0)


def test_strata_table_matches_pandas_crosstab():
    strata = np.repeat([2, 3, 4], 40)
    labels = np.tile(np.repeat([0, 1, 2, 3], 10), 3)
    ours = strata_table(strata, labels).set_index("elements")

    reference = pd.crosstab(pd.Series(strata), pd.Series(labels))
    for s in reference.index:
        assert ours.loc[s, "materials"] == pytest.approx(reference.loc[s].sum())
        assert ours.loc[s, "clusters_present"] == pytest.approx((reference.loc[s] >= 20).sum())


def test_kruskal_h_raises_on_length_mismatch():
    with pytest.raises(ValueError):
        kruskal_h(np.array([1.0, 2.0, 3.0]), np.array([0, 1]))
