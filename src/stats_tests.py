"""Do the clusters differ in critical temperature, and by how much?

Tests are fixed here before any Tc-by-cluster number is looked at, because
number_of_elements predicts Tc on its own. The primary test therefore permutes
within element-count strata; Dunn, effect sizes and two sensitivity runs follow.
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


def stratified_epsilon_squared(h_total, n, n_strata):
    """Effect size for the summed-H statistic, so the bands still apply.

    Each stratum contributes at most n_s - 1 to the sum, so the most the summed H
    can be is the sum of (n_s - 1), which is n - n_strata. Dividing by that puts
    the result back on a 0 to 1 scale. Dividing by n_strata as well would cap it
    at 1 / n_strata, and the 0.14 "large" band would be unreachable.
    """
    return h_total / (n - n_strata)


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


def main(clean_path, pca_path, labels_path, y_path, out_dir):
    elements = pd.read_csv(clean_path, usecols=["number_of_elements"])["number_of_elements"]
    strata = elements.clip(*STRATA_RANGE).to_numpy()
    labels = np.load(labels_path)
    y = np.load(y_path)
    X_pca = np.load(pca_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tests = []

    # ---- primary 1: does cluster matter beyond element count? ----
    h_strat, p_strat = stratified_permutation(y, labels, strata, N_PERM, SEED)
    eps = stratified_epsilon_squared(h_strat, len(y), len(np.unique(strata)))
    tests.append({"tier": "primary", "test": "stratified permutation (within element count)",
                  "comparison": "all 5 clusters", "statistic": h_strat, "p_raw": p_strat,
                  "p_corrected": p_strat, "effect_size": eps, "effect": effect_band(eps),
                  "ci_low": np.nan, "ci_high": np.nan, "n": len(y)})

    # ---- primary 2: the one cluster that beat the 3.5 noise baseline ----
    inside = y[labels == HEADLINE_CLUSTER]
    outside = y[labels != HEADLINE_CLUSTER]
    u, p_u = mannwhitneyu(inside, outside, alternative="two-sided")
    rank_biserial = 1 - 2 * u / (len(inside) * len(outside))
    lo, hi = median_diff_ci(inside, outside, N_BOOT, SEED)
    tests.append({"tier": "primary", "test": "Mann-Whitney U",
                  "comparison": f"C{HEADLINE_CLUSTER} vs rest", "statistic": u, "p_raw": p_u,
                  "p_corrected": p_u, "effect_size": abs(rank_biserial),
                  "effect": "rank-biserial", "ci_low": lo, "ci_high": hi, "n": len(y)})

    # ---- secondary 1: the naive, confounded version ----
    h_all, p_all = kruskal(*[y[labels == c] for c in np.unique(labels)])
    eps_all = epsilon_squared(h_all, len(y))
    tests.append({"tier": "secondary", "test": "Kruskal-Wallis (not stratified)",
                  "comparison": "all 5 clusters", "statistic": h_all, "p_raw": p_all,
                  "p_corrected": p_all, "effect_size": eps_all, "effect": effect_band(eps_all),
                  "ci_low": np.nan, "ci_high": np.nan, "n": len(y)})

    # ---- secondary 2: which pairs differ ----
    dunn = dunn_test(y, labels)
    for row in dunn.to_dict("records"):
        tests.append({"tier": "secondary", "test": "Dunn post-hoc (Holm)", **row,
                      "effect_size": np.nan, "effect": "median difference (K)"})

    # ---- sensitivity A: drop the clusters that failed the 3.5 noise baseline ----
    keep = np.isin(labels, STABLE_CLUSTERS)
    h_s, p_s = stratified_permutation(y[keep], labels[keep], strata[keep], N_PERM, SEED)
    eps_s = stratified_epsilon_squared(h_s, int(keep.sum()), len(np.unique(strata[keep])))
    tests.append({"tier": "sensitivity", "test": "stratified permutation, stable clusters only",
                  "comparison": "C1, C2, C4", "statistic": h_s, "p_raw": p_s,
                  "p_corrected": p_s, "effect_size": eps_s, "effect": effect_band(eps_s),
                  "ci_low": np.nan, "ci_high": np.nan, "n": int(keep.sum())})

    # ---- sensitivity B: drop points sitting on a cluster border ----
    core = silhouette_samples(X_pca, labels) > 0
    h_c, p_c = stratified_permutation(y[core], labels[core], strata[core], N_PERM, SEED)
    eps_c = stratified_epsilon_squared(h_c, int(core.sum()), len(np.unique(strata[core])))
    tests.append({"tier": "sensitivity", "test": "stratified permutation, core points only",
                  "comparison": "silhouette > 0", "statistic": h_c, "p_raw": p_c,
                  "p_corrected": p_c, "effect_size": eps_c, "effect": effect_band(eps_c),
                  "ci_low": np.nan, "ci_high": np.nan, "n": int(core.sum())})

    # ---- context: the confound itself, stated openly ----
    rho, p_rho = spearmanr(elements, y)
    tests.append({"tier": "context", "test": "Spearman correlation",
                  "comparison": "number_of_elements vs Tc", "statistic": rho, "p_raw": p_rho,
                  "p_corrected": p_rho, "effect_size": abs(rho), "effect": "rho",
                  "ci_low": np.nan, "ci_high": np.nan, "n": len(y)})

    tests_df = pd.DataFrame(tests)
    profile = cluster_profile(y, labels, elements.to_numpy())
    strata_df = strata_table(strata, labels)
    tests_df.to_csv(out_dir / "tests_table.csv", index=False)
    profile.to_csv(out_dir / "cluster_tc_profile.csv", index=False)
    strata_df.to_csv(out_dir / "strata_table.csv", index=False)
    plot_tc_by_cluster(y, labels, profile, out_dir / "tc_by_cluster.pdf")
    plot_tc_stratified(y, labels, strata, out_dir / "tc_by_cluster_stratified.pdf")

    print("element-count strata used for the permutation test")
    print(strata_df.to_string(index=False))

    print("\ncluster Tc profile (ordered by median)")
    print(profile.round(3).to_string(index=False))
    print(f"\ntests (alpha = {ALPHA}, {N_PERM} permutations, {N_BOOT} bootstrap draws)")
    print(tests_df.round(4).to_string(index=False))


if __name__ == "__main__":
    args = sys.argv[1:] or [ROOT / "results/data/clean.csv", ROOT / "results/data/X_pca.npy",
                            ROOT / "results/data/labels.npy", ROOT / "results/data/y.npy",
                            ROOT / "results/stats"]
    main(*args)
