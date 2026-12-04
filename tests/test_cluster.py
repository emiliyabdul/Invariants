"""Tests for src/cluster.py."""

import numpy as np
import pandas as pd
import pytest
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs
from scipy.spatial.distance import jaccard
from sklearn.metrics import (adjusted_rand_score, pairwise_distances_argmin,
                             silhouette_samples, silhouette_score)

from src.cluster import (
    ARI_BANDS,
    N_INIT,
    build_crosstab,
    bootstrap_labels,
    compute_agreement,
    compute_ari,
    compute_inertia,
    compute_silhouette,
    evaluate_k_range,
    fit_kmeans,
    jaccard_per_cluster,
    main,
    silhouette_per_cluster,
    summarise,
)

# metrics tests
def test_compute_inertia_matches_hand_and_sklearn():
    X = np.array([[0.0, 0.0], [0.0, 2.0], [10.0, 0.0], [10.0, 2.0]])
    labels = np.array([0, 0, 1, 1])
    centroids = np.array([[0.0, 1.0], [10.0, 1.0]])
    assert compute_inertia(X, labels, centroids) == pytest.approx(4.0)

    km = KMeans(n_clusters=2, n_init=10, random_state=42).fit(X)
    assert compute_inertia(X, km.labels_, km.cluster_centers_) == pytest.approx(km.inertia_)


def test_compute_silhouette_matches_sklearn():
    X, _ = make_blobs(n_samples=120, centers=3, cluster_std=0.5, random_state=42)
    labels, _ = fit_kmeans(X, k=3, seed=42)
    expected = silhouette_score(X, labels)
    assert compute_silhouette(X, labels, sample_size=500) == pytest.approx(expected, abs=1e-6)

def test_inertia_strictly_decreases_with_k():
    X, _ = make_blobs(n_samples=100, centers=5, cluster_std=0.8, random_state=42)
    inertias = []
    for k in range(2, 6):
        labels, centroids = fit_kmeans(X, k=k, seed=42)
        inertias.append(compute_inertia(X, labels, centroids))
    assert all(inertias[i] > inertias[i + 1] for i in range(len(inertias) - 1))


def test_ari_and_agreement_symmetry_and_bounds():
    rng = np.random.default_rng(42)
    a = rng.integers(0, 4, size=200)
    b = rng.integers(0, 4, size=200)

    ari_ab = compute_ari(a, b)
    ari_ba = compute_ari(b, a)
    acc_ab, _ = compute_agreement(a, b)
    acc_ba, _ = compute_agreement(b, a)

    # Symmetry
    assert ari_ab == pytest.approx(ari_ba)
    assert acc_ab == pytest.approx(acc_ba)

    # Valid bounds and near-zero ARI for independent random labels
    assert -1.0 <= ari_ab <= 1.0
    assert 0.0 <= acc_ab <= 1.0
    assert abs(ari_ab) < 0.1


def test_ari_and_agreement_label_invariance():
    a = np.array([0, 0, 0, 1, 1, 2, 2, 2])
    b_permuted = np.array([2, 2, 2, 0, 0, 1, 1, 1])
    c_noisy = np.array([2, 2, 0, 0, 0, 1, 1, 2])

    assert compute_ari(a, b_permuted) == pytest.approx(1.0)
    assert compute_ari(a, c_noisy) == pytest.approx(adjusted_rand_score(a, c_noisy))

    acc, aligned_ct = compute_agreement(a, b_permuted)
    assert acc == pytest.approx(1.0)
    assert np.diag(aligned_ct.to_numpy()).sum() == len(a)


def test_recovers_blobs_and_deterministic_seed():
    X, true_y = make_blobs(n_samples=150, centers=3, cluster_std=0.4, random_state=42)
    labels_1, _ = fit_kmeans(X, k=3, seed=42)
    labels_2, _ = fit_kmeans(X, k=3, seed=42)

    assert np.array_equal(labels_1, labels_2)
    assert compute_ari(true_y, labels_1) == pytest.approx(1.0)



# Edge cases
def test_silhouette_edge_cases():
    X, _ = make_blobs(n_samples=60, centers=2, cluster_std=0.4, random_state=42)

    # Single cluster
    assert compute_silhouette(X, np.zeros(len(X), dtype=int)) == pytest.approx(0.0)

    # Singleton cluster (one point alone in cluster 2)
    labels_singleton = np.array([0] * 30 + [1] * 29 + [2])
    score = compute_silhouette(X, labels_singleton, sample_size=100)
    assert -1.0 <= score <= 1.0
    assert not np.isnan(score)

    # Deterministic subsampling when len(X) > sample_size
    s1 = compute_silhouette(X, labels_singleton, sample_size=25, seed=7)
    s2 = compute_silhouette(X, labels_singleton, sample_size=25, seed=7)
    assert s1 == pytest.approx(s2)


def test_rectangular_crosstab_and_constant_matrix():
    # Different cluster counts (3 vs 4) in Hungarian matching
    labels_3 = np.array([0, 0, 1, 1, 2, 2])
    labels_4 = np.array([0, 1, 2, 2, 3, 3])
    acc, ct = compute_agreement(labels_3, labels_4)
    assert 0.0 <= acc <= 1.0
    assert ct.shape == (3, 3)

    # Constant matrix (all points identical)
    X_zero = np.zeros((20, 3))
    labels, centroids = fit_kmeans(X_zero, k=3, seed=42)
    assert compute_inertia(X_zero, labels, centroids) == pytest.approx(0.0)



# Types and Values tests
def test_error_cases_raise():
    X = np.ones((10, 4))
    with pytest.raises(ValueError):
        fit_kmeans(X, k=0)
    with pytest.raises(ValueError):
        fit_kmeans(X, k=15)
    with pytest.raises(ValueError):
        compute_inertia(X, np.zeros(10, dtype=int), np.zeros((2, 3)))
    with pytest.raises(ValueError):
        build_crosstab(np.array([0, 1, 0]), np.array([0, 1]))


def test_evaluate_k_range_and_main_outputs(tmp_path):
    X_pca, _ = make_blobs(n_samples=80, centers=3, n_features=4, cluster_std=0.5, random_state=42)
    X_scaled, _ = make_blobs(n_samples=80, centers=3, n_features=8, cluster_std=0.5, random_state=42)

    df = evaluate_k_range(X_pca, X_scaled, k_range=range(2, 5), seed=42, n_init=5)
    assert list(df["k"]) == [2, 3, 4]
    assert not df.isna().any().any()

    pca_file = tmp_path / "X_pca.npy"
    scaled_file = tmp_path / "X_scaled.npy"
    np.save(pca_file, X_pca)
    np.save(scaled_file, X_scaled)

    data_out = tmp_path / "data"
    cluster_out = tmp_path / "cluster"
    main(pca_file, scaled_file, data_out, cluster_out)

    labels = np.load(data_out / "labels.npy")
    assert len(labels) == len(X_pca)
    assert (cluster_out / "k_metrics.csv").exists()
    assert (cluster_out / "k1_k2_crosstab.csv").exists()
    assert (cluster_out / "k_selection.pdf").stat().st_size > 0
    assert (cluster_out / "pca_clusters.pdf").stat().st_size > 0
    assert (cluster_out / "k1_k2_crosstab.pdf").stat().st_size > 0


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
