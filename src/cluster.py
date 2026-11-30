"""K-means over a range of k, elbow + silhouette, labels; stability (seeds, bootstrap, K1 vs K2, ARI)."""


from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
import pandas as pd
from scipy.spatial.distance import cdist
import matplotlib
import matplotlib.pyplot as plt
from pathlib import Path
import numpy as np
import json
import sys
from src.preprocess import SEED


matplotlib.use("Agg")
K_RANGE = range(2, 11)
N_INIT = 20
CHOSEN_K = 5
COLOR = "#2a6fb0"
ROOT = Path(__file__).resolve().parents[1]
ALT_COLOR = "#d95f02"


def compute_inertia(X, labels, centroids):
    """Within-cluster sum of squared Euclidean distances."""
    
    inertia = float(np.sum((X-centroids[labels])**2))
    return inertia


def compute_silhouette(X, labels, sample_size=5000,seed= SEED):
    """Mean silhouette score on a deterministic subsample."""

    if len(X) > sample_size:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(X), size=sample_size, replace=False)
        X, labels = X[idx], labels[idx]
        
    dist = cdist(X, X, metric="euclidean")
    unique_labels = np.unique(labels)
    if len(unique_labels) < 2:
        return 0.0
    
    a = np.zeros(len(X))
    b = np.full(len(X), np.inf)
    
    for c in unique_labels:
        mask = labels == c
        other = ~mask
        if mask.sum() > 1:
            a[mask] = dist[np.ix_(mask, mask)].sum(axis=1) / (mask.sum() - 1)
        if other.any():
            mean_to_c = dist[np.ix_(other, mask)].mean(axis=1)
            b[other] = np.minimum(b[other], mean_to_c)

    s = (b - a) / np.maximum(a, b)
    return float(np.mean(s))


def build_crosstab(labels_a, labels_b, name_a= "K2_PCA", name_b= "K1_Scaled"):
    """Contingency table counting co-occurrences between two clusterings."""
    if len(labels_a) != len(labels_b):
        raise ValueError(f"Label arrays must have the same length ({len(labels_a)} != {len(labels_b)})")
    return pd.crosstab(
        pd.Series(labels_a, name=name_a),
        pd.Series(labels_b, name=name_b),
    )


def _comb2(n):
    """Binomial coefficient n choose 2."""
    return n * (n - 1) / 2.0


def compute_ari(labels_a, labels_b):
    """Self-written Adjusted Rand Index computed from the contingency table."""
    ct = build_crosstab(labels_a, labels_b).to_numpy()
    n = ct.sum()
    sum_comb_c = _comb2(ct).sum()
    sum_comb_a = _comb2(ct.sum(axis=1)).sum()
    sum_comb_b = _comb2(ct.sum(axis=0)).sum()

    expected = (sum_comb_a * sum_comb_b) / _comb2(n)
    max_index = 0.5 * (sum_comb_a + sum_comb_b)
    denom = max_index - expected
    return 1.0 if denom == 0 else float((sum_comb_c - expected) / denom)
    

def compute_agreement(labels_a, labels_b, name_a="K2_PCA", name_b= "K1_Scaled"):
    """Align arbitrary cluster IDs via Hungarian matching; return (accuracy, aligned_crosstab)."""
    
    ct = build_crosstab(labels_a, labels_b, name_a=name_a, name_b=name_b)
    row_ind, col_ind = linear_sum_assignment(-ct.to_numpy())
    aligned_ct = ct.iloc[row_ind, col_ind]
    matched = sum(ct.iat[r, c] for r, c in zip(row_ind, col_ind))
    accuracy = float(matched / ct.to_numpy().sum())
    return accuracy, aligned_ct
    
    
def fit_kmeans(X, k, seed = SEED, n_init = N_INIT):
    """Fit KMeans and return (labels, centroids)."""
    
    km = KMeans(n_clusters=k, n_init=n_init, random_state=seed)
    km.fit(X)
    return  km.labels_, km.cluster_centers_


def silhouette_per_cluster(X, labels, k, sample_size):
    """Mean silhouette and share of badly placed points, for each cluster separately.

    compute_silhouette() above averages over every point, which hides that one cluster
    can be solid while another is mush. Same subsample and same formula, kept per point.
    """
    rng = np.random.default_rng(SEED)
    idx = rng.choice(len(X), size=sample_size, replace=False) if len(X) > sample_size else np.arange(len(X))
    dist = cdist(X[idx], X[idx], metric="euclidean")
    lab = labels[idx]

    a = np.zeros(len(idx))
    b = np.full(len(idx), np.inf)
    for c in range(k):
        mask = lab == c
        other = ~mask
        if mask.sum() > 1:
            a[mask] = dist[np.ix_(mask, mask)].sum(axis=1) / (mask.sum() - 1)
        if other.any():
            b[other] = np.minimum(b[other], dist[np.ix_(other, mask)].mean(axis=1))
    s = (b - a) / np.maximum(a, b)

    return pd.DataFrame([{"cluster": c, "n_sampled": int((lab == c).sum()),
                          "mean_silhouette": s[lab == c].mean(),
                          "share_negative": float((s[lab == c] < 0).mean())}
                         for c in range(k)])


def evaluate_k_range(X_pca, X_scaled, k_range= K_RANGE, seed= SEED, n_init=N_INIT,):
    """Run k sweep computing inertia, silhouette, seed ARI/agreement, and K1-vs-K2 ARI/agreement."""    
    
    rows = []
    
    for k in k_range:
        labels_pca, centroids_pca = fit_kmeans(X_pca, k, seed=seed, n_init=n_init)
        labels_seed2, _ = fit_kmeans(X_pca, k, seed=seed+1, n_init=n_init)
        labels_scaled, _ = fit_kmeans(X_scaled, k, seed=seed, n_init=n_init)
        
        seed_agreement, _ = compute_agreement(labels_pca, labels_seed2)
        k1_k2_agreement, _ = compute_agreement(labels_pca, labels_scaled)
        
        rows.append({
            "k": k,
            "inertia": compute_inertia(X_pca, labels_pca, centroids_pca),
            "silhouette": compute_silhouette(X_pca, labels_pca, seed=seed),
            "seed_ari": compute_ari(labels_pca, labels_seed2),
            "seed_agreement": seed_agreement,
            "k1_k2_ari": compute_ari(labels_pca, labels_scaled),
            "k1_k2_agreement": k1_k2_agreement,
        })

    return pd.DataFrame(rows)
     
     
def _style_ax(ax) -> None:
    """Apply consistent project spine and grid styling."""
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(color="#e5e5e5", lw=0.6)
    ax.set_axisbelow(True)
      

def plot_k_selection(metrics_df, chosen_k, out):
    """3-panel PDF figure: Inertia (elbow), Silhouette, and ARI/Agreement across k."""

    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.6))
    k = metrics_df["k"]

    # Inertia (Elbow)
    axes[0].plot(k, metrics_df["inertia"], color=COLOR, lw=2, marker="o", ms=4)
    axes[0].set(xlabel="number of clusters (k)", ylabel="inertia (WCSS)", title="Elbow curve")

    # Silhouette score
    axes[1].plot(k, metrics_df["silhouette"], color=COLOR, lw=2, marker="o", ms=4)
    axes[1].set(xlabel="number of clusters (k)", ylabel="mean silhouette", title="Silhouette score")

    # Agreements 
    axes[2].plot(k, metrics_df["seed_ari"], color=COLOR, lw=2, marker="o", ms=4, label="Seed ARI (K2)")
    axes[2].plot(k, metrics_df["k1_k2_ari"], color=ALT_COLOR, lw=2, marker="s", ms=4, label="K1 vs K2 ARI")
    axes[2].plot(k, metrics_df["k1_k2_agreement"], color=ALT_COLOR, lw=1.4, ls="--", marker="^", ms=4,
                 label="K1 vs K2 accuracy")
    axes[2].set(xlabel="number of clusters (k)", ylabel="agreement score", ylim=(0, 1.05),
                title="Seed & preprocessing agreement")
    axes[2].legend(frameon=False, fontsize=7.5)

    for ax in axes:
        _style_ax(ax)
        ax.set_xticks(k)
        if chosen_k in k.values:
            ax.axvline(chosen_k, color="#666666", lw=1.1, ls="--")

    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def plot_pca_clusters(X_pca, labels, centroids, out):
    """2D scatter plot of PC1 vs PC2 colored by cluster assignment with centroids."""

    fig, ax = plt.subplots(figsize=(6.8, 5.2))
    unique_labels = np.unique(labels)
    cmap = plt.get_cmap("tab10")

    for c in unique_labels:
        mask = labels == c
        ax.scatter(
            X_pca[mask, 0], X_pca[mask, 1],
            s=6, alpha=0.55, color=cmap(c % 10),
            label=f"Cluster {c} (n={mask.sum():,})",
            rasterized=True,
        )

    ax.scatter(
        centroids[:, 0], centroids[:, 1],
        s=110, c="black", marker="X", edgecolor="white", linewidth=0.8,
        zorder=5, label="Centroids",
    )
    ax.set(xlabel="PC1", ylabel="PC2", title=f"K-means clusters in PCA space (k = {len(unique_labels)})")
    _style_ax(ax)
    ax.legend(frameon=False, fontsize=8, markerscale=1.8, loc="best")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def plot_crosstab_heatmap(aligned_ct, ari, agreement, out):
    """Annotated heatmap of the label-aligned K2 vs K1 contingency table."""

    mat = aligned_ct.to_numpy()
    fig, ax = plt.subplots(figsize=(5.8, 4.8))
    im = ax.imshow(mat, cmap="Blues", aspect="auto")

    thresh = mat.max() * 0.55
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            text_color = "white" if mat[i, j] > thresh else "#222222"
            ax.text(j, i, f"{mat[i, j]:,}", ha="center", va="center", fontsize=8.5, color=text_color)

    ax.set_xticks(range(mat.shape[1]), aligned_ct.columns)
    ax.set_yticks(range(mat.shape[0]), aligned_ct.index)
    ax.set(
        xlabel=f"Cluster ID ({aligned_ct.columns.name})",
        ylabel=f"Cluster ID ({aligned_ct.index.name})",
        title=f"Aligned K2 vs K1 contingency table\n(ARI = {ari:.3f}, matched accuracy = {agreement:.1%})",
    )
    fig.colorbar(im, ax=ax, label="materials", shrink=0.82)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    
    
def plot_k_grid(X_pca, k_list = (2, 3, 5), seed = SEED, n_init = N_INIT, out = Path("results/cluster/pca_clusters_grid.pdf"),):
    """Side-by-side 2D PCA scatter plots comparing cluster partitions across candidate k values."""
    fig, axes = plt.subplots(1, len(k_list), figsize=(4.4 * len(k_list), 3.8), sharex=True, sharey=True)
    cmap = plt.get_cmap("tab10")

    for ax, k in zip(axes, k_list):
        labels, centroids = fit_kmeans(X_pca, k, seed=seed, n_init=n_init)
        sil = compute_silhouette(X_pca, labels, seed=seed)

        for c in range(k):
            mask = labels == c
            ax.scatter(
                X_pca[mask, 0], X_pca[mask, 1],
                s=5, alpha=0.5, color=cmap(c % 10),
                label=f"C{c} ({mask.mean():.0%})",
                rasterized=True,
            )

        ax.scatter(
            centroids[:, 0], centroids[:, 1],
            s=85, c="black", marker="X", edgecolor="white", linewidth=0.7, zorder=5,
        )
        ax.set(xlabel="PC1 (40% var.)", title=f"k = {k} (silhouette = {sil:.3f})")
        _style_ax(ax)
        ax.legend(frameon=False, fontsize=7.5, markerscale=1.8, loc="best")

    axes[0].set_ylabel("PC2 (10% var.)")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def main(pca_path, scaled_path, data_dir, out_dir):
    """Load preprocessed arrays, run sweep + final chosen_k clustering, save CSVs/NPYs/PDFs."""
    
    X_pca = np.load(pca_path)
    X_scaled = np.load(scaled_path)
    
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    
    metrics_df = evaluate_k_range(X_pca, X_scaled)
    metrics_df.to_csv(out_dir / "k_metrics.csv", index=False)
    
    print(metrics_df.round(4).to_string(index=False))
    if CHOSEN_K in metrics_df["k"].values:
        k = CHOSEN_K 
    else:
        k = int(metrics_df.loc[metrics_df["silhouette"].idxmax(), "k"])
        
    labels_pca, centroids_pca = fit_kmeans(X_pca, k)
    labels_scaled, _ = fit_kmeans(X_scaled, k)
    
    ari = compute_ari(labels_pca, labels_scaled)
    agreement, aligned_ct = compute_agreement(labels_pca, labels_scaled)
    aligned_ct.to_csv(out_dir / "k1_k2_crosstab.csv")
    
    np.save(data_dir / "labels.npy", labels_pca)
    pd.DataFrame({"cluster": labels_pca}).to_csv(out_dir / "labels.csv", index=False)
    
    plot_k_selection(metrics_df, k, out_dir / "k_selection.pdf")
    plot_pca_clusters(X_pca, labels_pca, centroids_pca, out_dir / "pca_clusters.pdf")
    plot_crosstab_heatmap(aligned_ct, ari, agreement, out_dir / "k1_k2_crosstab.pdf")
    plot_k_grid(X_pca, k_list=(2, 3 ,5), out=out_dir / "pca_clusters_grid.pdf")
    
    counts = pd.Series(labels_pca).value_counts().sort_index()
    info = {
        "chosen_k": int(k),
        "n_init": N_INIT,
        "seed": SEED,
        "inertia": round(compute_inertia(X_pca, labels_pca, centroids_pca), 2),
        "silhouette": round(compute_silhouette(X_pca, labels_pca), 4),
        "k1_k2_ari": round(ari, 4),
        "k1_k2_agreement": round(agreement, 4),
        "cluster_counts": {f"cluster_{c}": int(n) for c, n in counts.items()},
    }
    (out_dir / "cluster_info.json").write_text(json.dumps(info, indent=2))

    per_cluster = silhouette_per_cluster(X_pca, labels_pca, k, 5000)
    per_cluster.to_csv(out_dir / "cluster_silhouette.csv", index=False)
    print("\nper-cluster silhouette (subsample of 5000)")
    print(per_cluster.round(4).to_string(index=False))

    run_stability(X_pca, X_scaled, labels_pca, k, out_dir)
    
# =============================================================================
# 3.5 Stability check
#
# The partition above is one run on one sample. This section re-runs it under
# small changes and measures how far the grouping moves from the reference.
#
#   seed            different random starting centroids
#   bootstrap       resample the rows with replacement -- the only variation
#                   that perturbs the DATA, so the only one that can really fail
#   K1_vs_K2        cluster the 81 scaled features instead of the 12 PCA scores
#   pca_components  cut PCA at 80% / 90% / 95% of variance
#   null_bootstrap  the same bootstrap on column-shuffled data, which has no
#                   joint structure. Without it a high ARI has no scale.
#
# Scoring reuses compute_ari / compute_agreement / build_crosstab from above, so
# cluster IDs are never compared directly. Global ARI can stay high while one
# cluster dissolves, so the bootstrap also reports a per-cluster Jaccard.
#
# The bands are fixed HERE, before the run, so the verdict cannot be chosen
# after seeing the numbers.
# =============================================================================

N_BOOTSTRAP = 100
N_REPEATS = 20
COMPONENT_VARIANTS = (7, 12, 17)  # 80% / 90% / 95% of variance, from pca_info.json
ARI_BANDS = ((0.90, "excellent"), (0.75, "good"), (0.60, "moderate"))
JACCARD_BANDS = ((0.85, "highly stable"), (0.75, "stable"), (0.60, "uncertain"))


def band(score, bands, worst):
    """Map a score to one of the interpretation bands fixed above."""
    for cut, name in bands:
        if score > cut:
            return name
    return worst


def compare(ref_labels, new_labels, variant, repeat):
    """One row of stability.csv: how far this re-run moved from the reference."""
    accuracy, _ = compute_agreement(ref_labels, new_labels)
    return {"variant": variant, "repeat": repeat,
            "ari": compute_ari(ref_labels, new_labels), "agreement": accuracy}


def jaccard_per_cluster(ref_labels, new_labels):
    """Best Jaccard overlap of each reference cluster with any new cluster."""
    ct = build_crosstab(ref_labels, new_labels).to_numpy()
    union = ct.sum(axis=1, keepdims=True) + ct.sum(axis=0, keepdims=True) - ct
    return (ct / union).max(axis=1)


def bootstrap_labels(X, k, seed):
    """Fit on a resample of the rows, then relabel every original row.

    ARI compares two labelings of the same objects, but a bootstrap sample
    repeats some rows and drops about 37% of them, so the fitted centroids are
    used to label the full matrix instead.
    """
    rng = np.random.default_rng(seed)
    _, centroids = fit_kmeans(X[rng.integers(0, len(X), len(X))], k, seed, N_INIT)
    return np.argmin(cdist(X, centroids, metric="euclidean"), axis=1)


def summarise(scores_by_group, bands, worst, key):
    """Mean, spread and 95% percentile interval for each group of scores."""
    rows = []
    for name, values in scores_by_group.items():
        v = np.asarray(values)
        rows.append({key: name, "n_repeats": len(v), "mean": v.mean(), "std": v.std(ddof=1),
                     "lo_2.5": np.percentile(v, 2.5), "hi_97.5": np.percentile(v, 97.5),
                     "verdict": band(v.mean(), bands, worst)})
    return pd.DataFrame(rows)


def plot_stability(stability_df, jaccards, cluster_df, null_jaccards, out):
    """Left: ARI under each variation. Right: per-cluster Jaccard over the resamples."""
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4))
    cmap = plt.get_cmap("tab10")

    variants = list(dict.fromkeys(stability_df["variant"]))
    boxes = axes[0].boxplot([stability_df.loc[stability_df["variant"] == v, "ari"].to_numpy()
                             for v in variants], patch_artist=True, widths=0.55)
    for patch, variant in zip(boxes["boxes"], variants):
        patch.set_facecolor(ALT_COLOR if variant == "null_bootstrap" else COLOR)
    axes[0].set_xticks(range(1, len(variants) + 1), variants, rotation=18, ha="right", fontsize=8)
    axes[0].set(ylabel="ARI vs the reference partition", title="Agreement under each variation")

    k = jaccards.shape[1]
    boxes = axes[1].boxplot([jaccards[:, c] for c in range(k)], patch_artist=True, widths=0.55)
    for c, patch in enumerate(boxes["boxes"]):
        patch.set_facecolor(cmap(c % 10))
    axes[1].set_xticks(range(1, k + 1),
                       [f"C{row.cluster}\n(n={row.n:,})" for row in cluster_df.itertuples()],
                       fontsize=8)
    axes[1].axhline(np.percentile(null_jaccards, 2.5, axis=0).min(), color=ALT_COLOR,
                    lw=1.3, ls="--", label="worst a noise cluster manages")
    axes[1].legend(frameon=False, fontsize=7.5, loc="lower right")
    axes[1].set(ylabel="Jaccard overlap with the reference cluster",
                title=f"Per-cluster stability, {jaccards.shape[0]} bootstrap resamples")

    for ax, bands in zip(axes, (ARI_BANDS, JACCARD_BANDS)):
        for patch in ax.patches:
            patch.set_alpha(0.6)
        for cut, name in bands:
            ax.axhline(cut, color="#999999", lw=0.9, ls="--")
            ax.text(0.01, cut, name, transform=ax.get_yaxis_transform(),
                    fontsize=7, va="bottom", color="#666666")
        ax.set_ylim(0, 1.06)
        _style_ax(ax)

    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def run_stability(X_pca, X_scaled, ref_labels, k, out_dir):
    """Re-run the clustering under every variation and score each run against the reference."""
    runs = []
    for r in range(N_REPEATS):
        runs.append(("seed", r, fit_kmeans(X_pca, k, SEED + 100 + r, N_INIT)[0]))
        runs.append(("K1_vs_K2", r, fit_kmeans(X_scaled, k, SEED + 200 + r, N_INIT)[0]))
    for r in range(N_BOOTSTRAP):
        runs.append(("bootstrap", r, bootstrap_labels(X_pca, k, SEED + 300 + r)))
    for n in COMPONENT_VARIANTS:
        if n >= min(X_scaled.shape):   # fewer features than the variant asks for
            continue
        X_alt = PCA(n_components=n, random_state=SEED).fit_transform(X_scaled)
        runs.append(("pca_components", n, fit_kmeans(X_alt, k, SEED, N_INIT)[0]))

    rows = [compare(ref_labels, labels, variant, r) for variant, r, labels in runs]
    jaccards = np.array([jaccard_per_cluster(ref_labels, labels)
                         for variant, _, labels in runs if variant == "bootstrap"])

    # null baseline: the same bootstrap on data whose columns were shuffled apart
    rng = np.random.default_rng(SEED)
    X_null = np.column_stack([rng.permutation(col) for col in X_pca.T])
    null_ref = fit_kmeans(X_null, k, SEED, N_INIT)[0]
    null_runs = [bootstrap_labels(X_null, k, SEED + 700 + r) for r in range(N_BOOTSTRAP)]
    rows += [compare(null_ref, labels, "null_bootstrap", r) for r, labels in enumerate(null_runs)]
    null_jaccards = np.array([jaccard_per_cluster(null_ref, labels) for labels in null_runs])

    stability_df = pd.DataFrame(rows)
    variant_df = summarise({v: g["ari"].to_numpy() for v, g in stability_df.groupby("variant", sort=False)},
                           ARI_BANDS, "unstable", "variant")
    cluster_df = summarise({c: jaccards[:, c] for c in range(k)},
                           JACCARD_BANDS, "not a cluster", "cluster")
    cluster_df["n"] = pd.Series(ref_labels).value_counts().sort_index().to_numpy()

    # a cluster only counts as real if it is steadier than the same clusters cut out of noise
    cluster_df["null_mean"] = null_jaccards.mean()
    cluster_df["null_lo_2.5"] = np.percentile(null_jaccards, 2.5, axis=0).min()
    cluster_df["beats_null"] = ((cluster_df["mean"] > cluster_df["null_mean"])
                                & (cluster_df["lo_2.5"] > cluster_df["null_lo_2.5"]))

    stability_df.to_csv(out_dir / "stability.csv", index=False)
    variant_df.to_csv(out_dir / "stability_summary.csv", index=False)
    cluster_df.to_csv(out_dir / "cluster_stability.csv", index=False)
    plot_stability(stability_df, jaccards, cluster_df, null_jaccards, out_dir / "stability.pdf")

    print("\nstability by variant (ARI against the reference partition)")
    print(variant_df.round(4).to_string(index=False))
    print("\nper-cluster stability over bootstrap resamples")
    print(cluster_df.round(4).to_string(index=False))


if __name__ == "__main__":
    args = sys.argv[1:] or [ROOT / "results/data/X_pca.npy", 
                            ROOT / "results/data/X_scaled.npy", 
                            ROOT / "results/data", 
                            ROOT / "results/cluster"]
    main(*args)