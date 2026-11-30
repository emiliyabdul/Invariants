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


def dunn_test(y, labels):
    """Every pair of clusters compared on ranks, then Holm-corrected."""
    ranks = rankdata(y)
    n = len(y)
    present = np.unique(labels)
    rows = []
    for i, a in enumerate(present):
        for b in present[i + 1:]:
            ra, rb = ranks[labels == a], ranks[labels == b]
            se = np.sqrt(n * (n + 1) / 12 * (1 / len(ra) + 1 / len(rb)))
            z = (ra.mean() - rb.mean()) / se
            lo, hi = median_diff_ci(y[labels == a], y[labels == b], N_BOOT, SEED)
            rows.append({"comparison": f"C{a} vs C{b}", "statistic": z,
                         "p_raw": 2 * norm.sf(abs(z)),
                         "median_diff": np.median(y[labels == a]) - np.median(y[labels == b]),
                         "ci_low": lo, "ci_high": hi, "n": len(ra) + len(rb)})
    out = pd.DataFrame(rows)
    out["p_corrected"] = holm(out["p_raw"].to_numpy())
    return out


def strata_table(strata, labels):
    """Size of each element-count stratum and how many clusters it contains.

    A stratified test can only compare clusters that co-occur inside a stratum, and
    shuffling inside a stratum needs enough materials there, so both are reported.
    """
    rows = []
    for s in np.unique(strata):
        mask = strata == s
        counts = np.bincount(labels[mask], minlength=labels.max() + 1)
        rows.append({"elements": int(s), "materials": int(mask.sum()),
                     "clusters_present": int((counts >= 20).sum())})
    return pd.DataFrame(rows)


def cluster_profile(y, labels, strata):
    """Median Tc, spread and typical element count for each cluster."""
    rows = []
    for c in np.unique(labels):
        mask = labels == c
        rows.append({"cluster": c, "n": int(mask.sum()),
                     "median_tc": np.median(y[mask]), "mean_tc": y[mask].mean(),
                     "q25": np.percentile(y[mask], 25), "q75": np.percentile(y[mask], 75),
                     "median_elements": np.median(strata[mask])})
    return pd.DataFrame(rows).sort_values("median_tc")


def plot_tc_by_cluster(y, labels, profile, out):
    """Tc per cluster, ordered by median, because 3.5 showed this is a gradient."""
    order = profile["cluster"].tolist()
    fig, ax = plt.subplots(figsize=(7, 4))
    boxes = ax.boxplot([y[labels == c] for c in order], patch_artist=True,
                       widths=0.55, showfliers=False)
    cmap = plt.get_cmap("tab10")
    for c, patch in zip(order, boxes["boxes"]):
        patch.set_facecolor(cmap(c % 10))
        patch.set_alpha(0.6)
    ax.set_xticks(range(1, len(order) + 1),
                  [f"C{c}\n(n={int(profile.loc[profile.cluster == c, 'n'].iloc[0]):,})"
                   for c in order], fontsize=8)
    ax.set(ylabel="critical temperature (K)",
           title="Tc by cluster, ordered by median")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(color="#e5e5e5", lw=0.6)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def plot_tc_stratified(y, labels, strata, out):
    """The key figure: does cluster still separate Tc inside one element count?"""
    values = np.unique(strata)
    fig, axes = plt.subplots(1, len(values), figsize=(2.5 * len(values), 3.8), sharey=True)
    cmap = plt.get_cmap("tab10")
    for ax, s in zip(axes, values):
        mask = strata == s
        present = [c for c in np.unique(labels) if (mask & (labels == c)).sum() >= 20]
        boxes = ax.boxplot([y[mask & (labels == c)] for c in present], patch_artist=True,
                           widths=0.6, showfliers=False)
        for c, patch in zip(present, boxes["boxes"]):
            patch.set_facecolor(cmap(c % 10))
            patch.set_alpha(0.6)
        ax.set_xticks(range(1, len(present) + 1), [f"C{c}" for c in present], fontsize=8)
        ax.set(title=f"{s} elements\n(n={int(mask.sum()):,})")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(color="#e5e5e5", lw=0.6)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("critical temperature (K)")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


