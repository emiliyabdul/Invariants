"""Tests for src/cluster.py and 3.5 stability checks"""

import numpy as np
import pytest
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs
from scipy.spatial.distance import jaccard
from sklearn.metrics import (adjusted_rand_score, pairwise_distances_argmin,
                             silhouette_samples, silhouette_score)

from src.cluster import (
    ARI_BANDS, N_INIT,
    build_crosstab, bootstrap_labels,
    compute_agreement, compute_ari,
    compute_inertia, compute_silhouette,
    fit_kmeans, jaccard_per_cluster, main,
    silhouette_per_cluster, summarise,
)

def test_inertia_and_silhouette_match_sklearn():
    X, _ = make_blobs(n_samples=90, centers=3, cluster_std=0.5, random_state=42)
    labels, centroids = fit_kmeans(X, k=3, seed=42)

    km = KMeans(n_clusters=3, n_init=20, random_state=42).fit(X)
    assert compute_inertia(X, labels, centroids) == pytest.approx(km.inertia_)
    assert compute_silhouette(X, labels, sample_size=500) == pytest.approx(
        silhouette_score(X, labels), abs=1e-6
    )


def test_ari_and_agreement_match_reference():
    a = np.array([0, 0, 0, 1, 1, 2, 2, 2])
    b_permuted = np.array([2, 2, 2, 0, 0, 1, 1, 1])
    c_noisy = np.array([2, 2, 0, 0, 0, 1, 1, 2])

    assert compute_ari(a, b_permuted) == pytest.approx(1.0)
    assert compute_ari(a, c_noisy) == pytest.approx(adjusted_rand_score(a, c_noisy))

    acc, ct = compute_agreement(a, b_permuted)
    assert acc == pytest.approx(1.0)
    assert ct.shape == (3, 3)


def test_silhouette_edge_cases():
    X, _ = make_blobs(n_samples=40, centers=2, cluster_std=0.4, random_state=42)

    # Single cluster returns 0.0
    assert compute_silhouette(X, np.zeros(len(X), dtype=int)) == pytest.approx(0.0)

    # Singleton cluster does not divide by zero
    labels_singleton = np.array([0] * 20 + [1] * 19 + [2])
    score = compute_silhouette(X, labels_singleton, sample_size=100)
    assert not np.isnan(score)


def test_invalid_inputs_raise():
    X = np.ones((10, 4))
    with pytest.raises(ValueError):
        fit_kmeans(X, k=0)
    with pytest.raises(ValueError):
        fit_kmeans(X, k=15)
    with pytest.raises(ValueError):
        compute_inertia(X, np.zeros(10, dtype=int), np.zeros((2, 3)))
    with pytest.raises(ValueError):
        build_crosstab(np.array([0, 1, 0]), np.array([0, 1]))


def test_main_writes_outputs(tmp_path):
    X_pca, _ = make_blobs(n_samples=60, centers=3, n_features=4, random_state=42)
    X_scaled, _ = make_blobs(n_samples=60, centers=3, n_features=8, random_state=42)

    pca_file = tmp_path / "X_pca.npy"
    scaled_file = tmp_path / "X_scaled.npy"
    np.save(pca_file, X_pca)
    np.save(scaled_file, X_scaled)

    main(pca_file, scaled_file, tmp_path / "data", tmp_path / "cluster")

    assert len(np.load(tmp_path / "data" / "labels.npy")) == len(X_pca)
    assert (tmp_path / "cluster" / "k_metrics.csv").exists()
    assert (tmp_path / "cluster" / "pca_clusters.pdf").stat().st_size > 0


# 3.5 stability tests
def test_silhouette_per_cluster_matches_sklearn():
    X, labels = make_blobs(n_samples=60, centers=3, cluster_std=1.2, random_state=0)
    # sample_size above n skips the subsample, so the comparison is exact
    ours = silhouette_per_cluster(X, labels, 3, 1000)
    reference = silhouette_samples(X, labels)
    for c in range(3):
        assert ours.loc[c, "mean_silhouette"] == pytest.approx(reference[labels == c].mean())
        assert ours.loc[c, "share_negative"] == pytest.approx((reference[labels == c] < 0).mean())


def test_jaccard_per_cluster_matches_scipy():
    ref = np.array([0, 0, 0, 1, 1, 2, 2, 2, 2])
    new = np.array([1, 1, 2, 0, 0, 2, 2, 2, 1])
    ours = jaccard_per_cluster(ref, new)
    for c in np.unique(ref):
        # scipy returns the Jaccard DISTANCE between two boolean masks
        best = max(1.0 - jaccard(ref == c, new == d) for d in np.unique(new))
        assert ours[c] == pytest.approx(best)


def test_bootstrap_labels_matches_pairwise_distances_argmin():
    X, _ = make_blobs(n_samples=50, centers=3, cluster_std=0.6, random_state=1)
    ours = bootstrap_labels(X, 3, seed=7)

    rng = np.random.default_rng(7)
    _, centroids = fit_kmeans(X[rng.integers(0, len(X), len(X))], 3, 7, N_INIT)
    assert np.array_equal(ours, pairwise_distances_argmin(X, centroids))


def test_summarise_matches_numpy():
    values = np.linspace(0.4, 1.0, 25)
    row = summarise({"v": values}, ARI_BANDS, "unstable", "variant").iloc[0]
    assert row["mean"] == pytest.approx(values.mean())
    assert row["std"] == pytest.approx(values.std(ddof=1))
    assert row["lo_2.5"] == pytest.approx(np.percentile(values, 2.5))
    assert row["hi_97.5"] == pytest.approx(np.percentile(values, 97.5))


def test_stability_error_cases_raise():
    with pytest.raises(ValueError):
        jaccard_per_cluster(np.array([0, 1, 0]), np.array([0, 1]))
    with pytest.raises(ValueError):
        bootstrap_labels(np.ones((5, 2)), k=9, seed=0)
