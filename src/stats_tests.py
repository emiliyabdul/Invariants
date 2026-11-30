"""Do the clusters differ in critical temperature, and by how much?

Every test below was fixed before any Tc-by-cluster number was computed, because
`number_of_elements` alone predicts Tc (Spearman 0.699) and also drives PC1
(r = 0.880), so an unstratified test is significant before it is run.

Order of evidence:
  primary     stratified permutation test  -> does cluster matter BEYOND element count?
              C4 vs the rest               -> the one cluster that beat the 3.5 noise baseline
  secondary   plain Kruskal-Wallis, Dunn post-hoc, effect sizes with CIs
  sensitivity stable clusters only, core points only
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import kruskal, mannwhitneyu, norm, rankdata, spearmanr
from sklearn.metrics import silhouette_samples

ROOT = Path(__file__).resolve().parents[1]
SEED = 42
ALPHA = 0.05
N_PERM = 10000
N_BOOT = 2000
STRATA_RANGE = (2, 7)  # element counts outside this are folded into the end strata
STABLE_CLUSTERS = (1, 2, 4)  # clusters that held up in 3.5; C0 and C3 did not
HEADLINE_CLUSTER = 4  # the only cluster more coherent than the 3.5 noise baseline
EFFECT_BANDS = ((0.14, "large"), (0.06, "medium"), (0.01, "small"))
COLOR = "#2a6fb0"


def effect_band(epsilon_squared):
    """Name the effect size using bands fixed before the run."""
    for cut, name in EFFECT_BANDS:
        if epsilon_squared >= cut:
            return name
    return "negligible"


def holm(pvalues):
    """Holm-Bonferroni step-down correction for multiple comparisons."""
    p = np.asarray(pvalues)
    order = np.argsort(p)
    adjusted = np.empty(len(p))
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adjusted[i] = min(running, 1.0)
    return adjusted


def kruskal_h(ranks, labels):
    """Kruskal-Wallis H from ranks that are already computed."""
    n = len(ranks)
    sums = np.bincount(labels, weights=ranks)
    counts = np.bincount(labels)
    nonempty = counts > 0
    return 12.0 / (n * (n + 1)) * np.sum(sums[nonempty] ** 2 / counts[nonempty]) - 3 * (n + 1)


def epsilon_squared(h, n):
    """Effect size for Kruskal-Wallis: the share of rank variance explained."""
    return h / (n - 1)


def median_diff_ci(a, b, n_boot, seed):
    """Bootstrap percentile interval for the difference of two medians."""
    rng = np.random.default_rng(seed)
    diffs = (np.median(rng.choice(a, (n_boot, len(a))), axis=1)
             - np.median(rng.choice(b, (n_boot, len(b))), axis=1))
    return np.percentile(diffs, 2.5), np.percentile(diffs, 97.5)


def stratified_permutation(y, labels, strata, n_perm, seed):
    """Permute Tc inside each element-count stratum, so element count is held fixed.

    Anything left after that cannot be explained by element count. The statistic is
    the Kruskal-Wallis H summed over strata.
    """
    ranks, groups = [], []
    for s in np.unique(strata):
        mask = strata == s
        ranks.append(rankdata(y[mask]))
        groups.append(labels[mask])

    observed = sum(kruskal_h(r, g) for r, g in zip(ranks, groups))
    rng = np.random.default_rng(seed)
    at_least_as_extreme = 0
    for _ in range(n_perm):
        total = sum(kruskal_h(rng.permutation(r), g) for r, g in zip(ranks, groups))
        if total >= observed:
            at_least_as_extreme += 1
    return observed, (at_least_as_extreme + 1) / (n_perm + 1)


