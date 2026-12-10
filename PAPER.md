# Notes for the paper writer

Information from each pipeline stage that the paper needs: what was done, why, results,
and where the files are. This is not the paper text.

## Project overview

**Research question.** Do superconducting materials fall into natural families according
to their features, and do those families differ in critical temperature (Tc)? Robustness
part: is the family structure stable under a different random seed, sample, or
preprocessing route?

**Logic of the pipeline.**
1. *Explore:* cluster materials with k-means on their features only; Tc is hidden.
2. *Check:* re-run the clustering under different seeds, bootstrap samples and K1 vs K2,
   and measure agreement (adjusted Rand index).
3. *Test:* only if the groups are stable, test whether their Tc differs and how much.
4. *Interpret:* what the groups mean and do not mean.

**Why Tc is hidden while clustering.** If Tc were used to build the groups, finding that
the groups differ in Tc would be circular: the difference would be created by the method.
Tc is therefore kept out of every clustering input and only used in 3.6.

| Stage | Status | Main output |
|---|---|---|
| 3.1 load_clean | done | `results/data/clean.csv` (15,170 materials) |
| 3.2 eda | done | figures justifying scaling, PCA and the test choice |
| 3.3 preprocess | done | `X_pca.npy` (K2), `X_scaled.npy` (K1), `y.npy` |
| 3.4 cluster | done | labels, k chosen by elbow + silhouette |
| 3.5 stability | done | `stability.csv`, per-cluster Jaccard, null baseline |
| 3.6 stats_tests | done | `tests_table.csv`, stratified permutation test, effect-size bracket |
| 3.7 figures_tables | to do | every figure and table in the paper |

---

## 3.1 load_clean — DONE

**Feeds paper sections:** Dataset, Limitations.

### What it is for
Read the raw data, check its quality, and remove or flag problems before any analysis.
Every later result depends on this step: k-means is sensitive to outliers, and duplicate
rows can inflate cluster sizes and the confidence of statistical tests.

### Data source
- UCI Superconductivity dataset, original paper: Hamidieh, K. (2018). *A data-driven
  statistical model for predicting the critical temperature of a superconductor.*
  Computational Materials Science, 154, 346–354.
- Downloaded from the Kaggle mirror `munumbutt/superconductor-dataset` (no login needed).
- Raw file: `data/raw/train.csv`, 21,263 rows × 82 columns.
- 81 numeric features + target `critical_temp` (critical temperature, K).
- Features: 8 elemental properties (atomic mass, first ionisation energy, atomic radius,
  density, electron affinity, fusion heat, thermal conductivity, valence) × 10 summary
  statistics (mean, weighted mean, geometric mean, weighted geometric mean, entropy,
  weighted entropy, range, weighted range, std, weighted std) + number of elements.

### How to reproduce
```
python src/download_data.py   # -> data/raw/train.csv
python src/load_clean.py      # -> results/data/clean.csv, results/logs/cleaning_log.csv
pytest tests/test_clean.py
```
Outputs are gitignored; they regenerate from the raw data.

### What was done and the results

| Step | Rule | Result |
|---|---|---|
| Load | Check target column exists and all columns are numeric | OK |
| Missing values | Drop rows with any missing value | 0 found |
| Duplicates | Drop exact duplicate rows | **66 rows removed** |
| Repeated materials | Rows with identical features (same material measured several times) merged into one row, target = median | **8,401 rows → 2,374 materials (6,027 rows removed)** |
| Constant columns | Drop features with only one value | 0 found |
| Extreme values | Flag values with \|z\| > 4 | **3,440 values in 41 columns, flagged and kept** |
| **Final** | | **15,170 unique materials × 82 columns** |

Columns with the most extreme values: range_FusionHeat (251), wtd_range_Density (210),
wtd_std_FusionHeat (206), wtd_range_atomic_mass (202), std_FusionHeat (191).

### Row count, step by step
| Step | Rows |
|---|---|
| Raw data | 21,263 |
| − 66 exact duplicates (same features **and** same Tc) | 21,197 |
| Of these, 8,401 rows share their features with at least one other row but have a different Tc. They form 2,374 groups; each group is one material measured several times (2 to 110 times; most often 2). | |
| Each group becomes one row (median Tc): 8,401 − 2,374 = 6,027 rows fewer | |
| **Final** = 21,263 − 66 − 8,401 + 2,374 | **15,170** |

The 15,170 materials are 2,374 that were measured more than once and 12,796 that appeared
only once. Every row is now one unique material.

### What |z| > 4 means and why extreme values are kept
- **z-score:** z = (value − mean) / standard deviation, i.e. how many standard deviations a
  value lies from the column mean. |z| > 4 is a strict cut-off: in normally distributed
  data only about 1 value in 16,000 lies that far out.
- **3,440 is a count of cells, not rows.** The data has 15,170 × 81 = 1,228,770 feature
  values; 3,440 of them (**0.28%**) are flagged. They sit in **1,343 materials (8.9%)**, which
  have at least one flagged value.
- **Why more than a normal distribution predicts** (about 78 expected vs 3,440 observed):
  many features have long right tails (EDA, `feature_distributions.pdf`), so far-out
  values are a property of the data, not a sign of errors.
- **Why they are kept:** an outlier is removed when it is an *error* (e.g. a negative mass).
  Here the features are *computed from the chemical formula*, not measured by an
  instrument, so an extreme value cannot be a measurement error: it describes a real
  material made of unusual elements. Deleting them would remove 8.9% of the materials,
  and unusual materials may form a family of their own, which is what the project looks
  for. K-means is sensitive to extreme points, so their influence is reduced instead by
  standardisation and PCA (3.3).
- The flag exists to document that these values were seen and kept on purpose.

### Decisions and why (for the Methods/Dataset text)
- **Duplicates removed:** an exact copy of a row adds no information but would make a
  cluster look bigger and a test look more confident than it is.
- **Repeated materials merged:** the features are computed from the chemical formula, so
  rows with identical features are the same material measured more than once (different
  papers report different Tc). The research question is about materials, so each material
  must count once: otherwise heavily studied materials pull k-means centroids and make
  statistical tests look more confident than they are (rows would not be independent).
  The **median** Tc is used because it is robust to one outlying measurement. Side effect:
  the maximum Tc drops from 185 K to 143 K, because the 185 K value was one of several
  measurements of a material whose median is lower.
- **Extreme values kept, not deleted:** the features are computed from the chemical
  formula, so an extreme value is a real but unusual material, not an error. Removing them
  could delete materials with unusual compositions, which may be a family of their own.
  Their effect on k-means is reduced later by standardisation and PCA (3.3). Details above.
- **|z| > 4 threshold** was chosen before looking at the results, not tuned.
- **Nothing is removed silently:** each step logs what it removed
  (`results/logs/cleaning_log.csv`), and a test checks rows removed = rows logged.

### Sensitivity check: do the judgment calls change the data?
Two choices in this stage have no single right answer, so both were tested
(`results/logs/sensitivity.csv`, produced by the same script):

| Check | Result |
|---|---|
| Merge repeated materials with **median** vs **mean** Tc | Practically identical: Tc mean 33.63 vs 33.60 K, median 19.0 vs 19.1 K, max 143 K, skew 0.88, share below 10 K 37.5% and at 70–100 K 17.9% in both |
| Repeated materials where mean and median differ by > 5 K | 68 of 2,374 (2.9%) |
| Values flagged at \|z\| > 3 / 4 / 5 | 11,979 / 3,440 / 1,097 |

**Conclusion:** the median-vs-mean choice does not change any downstream number, so the
result does not depend on it; the median is kept because it is robust to the few
materials (2.9%) whose measurements disagree. The \|z\| threshold only changes how many
values are *flagged*; nothing is removed at any threshold, so it has no effect on the data
used by later stages.

### Tests (`tests/test_clean.py`, 7 tests, all passing)
- Duplicates removed, all columns kept.
- Repeated materials merged into one row with the median target.
- Sensitivity check compares median and mean correctly and does not modify the input.
- Constant column dropped and recorded in the log.
- Rows removed equal rows logged (no silent data loss).
- Extreme values flagged but not removed.
- Missing target column raises an error.

### Limitations to mention
- Repeated measurements of the same material are merged (above), so each row is one
  material. Materials that are different but chemically very close (e.g. small doping
  changes) remain separate rows and may still be related, so independence is improved but
  not perfect. The Kaggle mirror has no chemical formulas (`unique_m.csv` in the UCI
  release), so families of related formulas could not be checked.

### Figures/tables for the paper
- No figures from this stage. The cleaning table above can go into the Dataset section.

---

## 3.2 eda — DONE

**Feeds paper sections:** Dataset, Methods (justification of each method choice).

### What it is for
Look at the shape of the data before choosing methods. Each figure supports one decision
later in the pipeline: which statistical test (3.6), whether to standardise (3.3), and
whether PCA is justified (3.3/K2).

### How to reproduce
```
python -m src.eda      # reads results/data/clean.csv -> results/eda/
```
Outputs are gitignored; they regenerate from the cleaned data.

### Outputs (`results/eda/`)
| File | What it shows |
|---|---|
| `target_distribution.pdf` | Histogram of critical temperature (linear + log), QQ plot vs normal |
| `feature_scales.pdf` | Standard deviation of all 81 features, log axis |
| `feature_distributions.pdf` | Histograms of the 8 `mean_*` features (one per property) |
| `correlation_matrix.pdf` | 81×81 Pearson correlation heatmap, grouped by property |
| `eda_summary.csv` | Numbers quoted below |
| `feature_describe.csv` | describe() table of every feature |

### Results and the decision each one supports

| Finding | Numbers | Decision |
|---|---|---|
| Target is skewed and **bimodal**: a large peak at low Tc (< 10 K) and a second peak near 80–90 K. QQ plot is far from the line. | mean 33.6 K, median 19.0 K, skew 0.88, range 0.0003–143 K; 37% of materials below 10 K, 17% at 70–100 K | Normality fails, so use **rank-based tests (Kruskal-Wallis)** or a permutation test in 3.6, not ANOVA. |
| Feature scales differ by orders of magnitude. | std from 0.28 (wtd_entropy_ElectronAffinity) to 4,097 (range_Density), ratio ≈ 14,500× | K-means uses Euclidean distance, so without scaling a few large-unit features would dominate. **Standardise all features** in 3.3. |
| Features are correlated, mostly in blocks within the same property (the 10 statistics of one property move together), plus some blocks across properties (e.g. atomic mass and density). | 5.1% of feature pairs have \|r\| > 0.8, 2.1% have \|r\| > 0.9; mean \|r\| 0.47 within a property vs 0.33 across | Redundant features get extra weight in distances, so **PCA (option K2)** is reasonable. The explained-variance curve in 3.3 confirms how many components are needed. |
| Individual features are skewed and several are multimodal (e.g. mean_Valence takes a few discrete levels, mean_FusionHeat and mean_Density have long right tails). | see `feature_distributions.pdf` | Supports keeping extreme values (3.1) and relying on standardisation + PCA rather than deleting points. |

### Tests (`tests/test_eda.py`, 6 tests, all passing)
- Summary numbers are correct on a hand-built table (correlated pair share, std ratio,
  median, skew sign).
- The target is excluded from the feature statistics.
- Each of the 4 plot functions writes a valid PDF.

### Notes for the writer
- The bimodal target is worth one sentence in the Results: it hints at two broad groups of
  superconductors (low-Tc and high-Tc, likely cuprates). Clusters are built **without** the
  target, so whether they line up with this split is a real question for 3.6, not a given.
- Suggested figures for the paper: `target_distribution.pdf` (justifies the test choice) and
  `correlation_matrix.pdf` (justifies PCA). The other plots can go in an appendix or be
  described in one line.
- Overall correlation is moderate (only ~5% of pairs above 0.8), so do not overstate
  redundancy; the strong part is within each property's block.

---

## 3.3 preprocess — DONE

**Feeds paper sections:** Methods (preprocessing), Results (PCA variance figure).

### What it is for
Turn the cleaned table into the matrices k-means will use. K-means measures Euclidean
distance, so features must be on the same scale, and redundant features should not get
extra weight. The target is kept out so clusters cannot be built from it (circularity).

### How to reproduce
```
python -m src.preprocess   # reads results/data/clean.csv
```
Outputs are gitignored; they regenerate from the cleaned data.

### Outputs
| File | Content | Used by |
|---|---|---|
| `results/data/X_scaled.npy` | 15,170 × 81 standardised features (mean 0, std 1) | clustering option **K1** (comparison variant in stability) |
| `results/data/X_pca.npy` | 15,170 × 12 PCA scores | clustering option **K2** (default) |
| `results/data/y.npy` | 15,170 critical temperatures | **only** stats_tests (3.6) |
| `results/preprocess/pca_variance.pdf` | cumulative explained-variance curve | paper figure |
| `results/preprocess/pca_info.json` | component count, variance, seed, top loadings | numbers below |

**All files keep the row order of `clean.csv`.** Cluster labels are matched to `y` by position.

### What was done and the results
| Step | Choice | Result |
|---|---|---|
| Split | Target removed from the feature matrix (asserted in code and tested) | 81 features, target stored separately |
| Scale | `StandardScaler` on all 81 features | every feature mean 0, std 1 |
| PCA | Smallest number of components explaining ≥ 90% variance (rule fixed in advance) | **12 components, 90.9% variance** |
| Seed | `random_state = 42` | PCA output identical across runs (tested) |

Other variance levels for reference: 7 components = 80%, 12 = 90%, 17 = 95%.
PC1 + PC2 explain 49.8%, so a 2D scatter coloured by cluster shows about half the variance.

### What the main components mean (top loadings)
- **PC1 (~40% of variance):** range/std/entropy of ionisation energy and atomic radius, i.e.
  **how different the elements in a material are from each other** (compositional spread).
- **PC2:** fusion heat spread and mean atomic radius, i.e. **which kind of elements** are present.
- **PC3:** entropy of several properties, i.e. **how evenly the elements are mixed**.
These help the cluster stage describe what separates the families.

### Decisions and why
- **Standardise all features:** EDA showed scales differing ~14,500×; without scaling,
  range_Density alone would dominate the distances.
- **PCA to 12 components:** the curve rises steeply and flattens after ~12 components, so
  81 correlated features compress to 12 with little loss (81 → 12, 90.9% kept). This removes
  redundancy (EDA: strong within-property correlation) and noise.
- **90% threshold** chosen before seeing the curve (common convention), not tuned.
- **Scaler fitted on all rows:** clustering is unsupervised, there is no train/test split,
  so there is no leakage.
- **Target never enters the clustering input** (plan section 5, circularity).

### Tests (`tests/test_preprocess.py`, 4 tests, all passing)
- Target column absent from the clustering input.
- Scaled features have mean ≈ 0 and std ≈ 1.
- PCA picks the smallest number of components reaching the threshold.
- Same seed gives identical PCA output.

### Figures for the paper
- `pca_variance.pdf`: justifies the component count (Methods).

### Notes for the cluster stage
- Use `X_pca.npy` for K2 (default) and `X_scaled.npy` for K1 (stability comparison).
- Do **not** load `y.npy` before 3.6.

---

## What stages 3.1–3.3 tell us so far

**Quality of the data work (evidence):**
- Every number above was recomputed with independent code and matches.
- A fresh clone regenerates all outputs byte-for-byte identically (seed 42, deterministic steps).
- 17 tests pass (7 cleaning, 6 EDA, 4 preprocessing).
- Both judgment calls (median vs mean, |z| threshold) were tested and do not change the data.

**What the data suggests for the research question (promising, not yet proof):**
- **Tc is bimodal** (37% below 10 K, 17% at 70–100 K): a sign that low-Tc and high-Tc
  groups of materials may exist.
- **PCA compresses 81 features to 12 with 90.9% of the variance kept**, so the feature
  space has strong structure, which is good for k-means.
- **Not yet known:** whether real, stable families exist. K-means always returns k groups,
  even when there is no structure. Stability (3.5) and the Tc tests (3.6) answer this.

**Limitations carried forward:** chemically very similar materials (e.g. small doping
changes) are still separate rows, so independence is improved but not perfect.


## 3.4 cluster — DONE

**Feeds paper sections:** Methods (clustering & model selection), Results (cluster structure, $k$-selection curves, and multi-$k$ visual comparison).

### What it is for
Propose candidate material families from the feature space alone (`critical_temp` remains strictly excluded). Because k-means always partitions data into $k$ Voronoi regions even when no discrete boundaries exist, we sweep across $k = 2 \dots 10$ and evaluate multiple criteria side by side—compactness (inertia), separation (silhouette), and partition consistency across random seeds and preprocessing routes (Adjusted Rand Index and Hungarian-aligned accuracy)—before locking in a single partition (`CHOSEN_K`) for Stage 3.5 (stability) and Stage 3.6 (hypothesis testing).

### How to reproduce
```bash
python -m src.cluster   # reads results/data/X_pca.npy, X_scaled.npy -> results/cluster/
pytest tests/test_cluster.py
```
Outputs are gitignored; they regenerate deterministically from the preprocessed arrays (`SEED = 42`, `N_INIT = 20`).

### Outputs (`results/cluster/` & `results/data/`)
| File | Content | Used by |
|---|---|---|
| `results/data/labels.npy` | 15,170 integer cluster IDs (`0 .. k−1`, Option K2) | `stability.py` (3.5), `stats_tests.py` (3.6) |
| `results/cluster/labels.csv` | Human-readable cluster assignment per material (row-aligned with `clean.csv`) | inspection, downstream tables |
| `results/cluster/k_metrics.csv` | Inertia, silhouette, seed ARI/accuracy, and K1-vs-K2 ARI/accuracy for $k = 2 \dots 10$ | Methods / Results table |
| `results/cluster/k1_k2_crosstab.csv` | Hungarian-aligned contingency table between K2 (PCA) and K1 (scaled) at `CHOSEN_K` | Results / robustness comparison |
| `results/cluster/k_selection.pdf` | 3-panel curve of elbow (inertia), silhouette, and ARI/agreement across $k$ | paper figure (Methods/Results) |
| `results/cluster/pca_clusters.pdf` | 2D scatter of PC1 vs PC2 coloured by cluster assignment with centroids at `CHOSEN_K` | paper figure (Results) |
| `results/cluster/pca_clusters_grid.pdf` | Side-by-side 2D PCA scatter plots comparing partitions at $k \in \{2, 3, 5\}$ | paper figure (Methods/Results) |
| `results/cluster/k1_k2_crosstab.pdf` | Annotated heatmap of the aligned K2 vs K1 contingency matrix at `CHOSEN_K` | paper figure / appendix |
| `results/cluster/cluster_silhouette.csv` | Per cluster: mean silhouette and share of points with $s<0$ | Results table (3.4), stability reading (3.5) |

**All label files preserve the exact row order of `clean.csv`**, so labels match `y.npy` by position without ever loading `critical_temp` during clustering.

### What was done and the results
| Step | Choice | Result |
|---|---|---|
| Algorithm | `KMeans` (`n_init = 20`, `random_state = 42`) on 12 PCA components (Option K2) | deterministic partition across runs (tested) |
| $k$ sweep | Evaluated $k \in \{2, \dots, 10\}$ using self-written inertia, subsample silhouette (`sample_size = 5000`), seed ARI (`seed = 42` vs `43`), and K1-vs-K2 ARI/accuracy | full table in `k_metrics.csv` |
| Sweep findings | Inertia decreases smoothly (718k $\to$ 382k); silhouette peaks at $k = 2$ (0.376), stays elevated at $k = 3$ (0.336) and $k = 4$ (0.330), then drops at $k = 5$ (0.293); seed & K1–K2 ARI remain $\approx 1.00$ at $k \in \{2, 3, 5\}$ but drop sharply at $k = 4$ (K1–K2 ARI $\approx 0.68$) and $k = 6$ (seed ARI $\approx 0.82$) | $k = 4$ and $k = 6$ ruled out due to instability |
| Selected $k$ | `CHOSEN_K = 5` (locked in after inspecting `k_selection.pdf` and `pca_clusters_grid.pdf`) | Inertia = `[FILL IN from k_metrics.csv]`, Silhouette = `0.293` |
| Seed check | K2 (`seed = 42`) vs K2 (`seed = 43`) at $k = 5$ | ARI $\approx 1.00$, matched accuracy $\approx 100\%$ |
| K1 vs K2 check | Option K2 (12 PCs) vs Option K1 (81 scaled features) at $k = 5$ | ARI $\approx 1.00$, matched accuracy $\approx 99\%$ |
| Cluster sizes | Distribution of the 15,170 materials across the 5 clusters | `[FILL IN from pca_clusters.pdf legend: Cluster 0..4 counts]` |

### Visual comparison across candidate $k$ (`pca_clusters_grid.pdf`)
- **$k = 2$ (silhouette = 0.376, seed & K1–K2 ARI $\approx 1.00$):** Splits the material space primarily along **PC1** (compositional spread: range/std/entropy of ionisation energy and atomic radius) into two macro-families—chemically simple/low-spread materials versus multi-element/high-spread compounds. While this maximizes silhouette and echoes the bimodal target hypothesis from EDA, it merges distinct multi-element subgroups into one large cluster.
- **$k = 3$ (silhouette = 0.336, seed & K1–K2 ARI $\approx 1.00$):** Sits at the primary bend of the inertia curve. The high-PC1 multi-element macro-group separates along **PC2** (fusion heat spread and mean atomic radius) into two branches while maintaining near-perfect agreement across random seeds and preprocessing routes.
- **$k = 5$ (`CHOSEN_K`, silhouette = 0.293, seed & K1–K2 ARI $\approx 1.00$):** Subdivides the compositional space into five finer material families without sacrificing seed stability or K1-vs-K2 preprocessing consistency (unlike $k = 4$ and $k = 6$, which exhibit sharp agreement drops).

### Decisions and why (for the Methods/Results text)
- **Option K2 (12 PCA components) as reference clustering:** EDA revealed strong within-property correlation blocks, and `preprocess` compressed 81 standardized features into 12 orthogonal components retaining 90.9% of variance. Clustering in PCA space prevents redundant summary statistics of the same property from over-weighting Euclidean distances, while Option K1 (`X_scaled.npy`) is clustered in parallel to test sensitivity to preprocessing.
- **Multiple selection criteria side by side:** Inertia decreases monotonically with $k$ (making the elbow gradual), whereas silhouette rewards compact spherical clusters and favors small $k$. Combining inertia, silhouette, seed ARI, and K1-vs-K2 agreement prevents relying on a single biased metric and exposes unstable $k$ values ($k = 4, 6$).
- **Multiple initialisations (`n_init = 20`) and fixed seed (`42`):** K-means can converge to suboptimal local minima depending on initial centroids; 20 restarts with a fixed seed ensure reproducible, low-inertia partitions.
- **Self-written evaluation & alignment metrics:** Within-cluster sum of squares (inertia), deterministic subsample silhouette score, contingency tables (`pd.crosstab`), Adjusted Rand Index (ARI), and optimal one-to-one label matching via the Hungarian algorithm (`scipy.optimize.linear_sum_assignment`) are implemented directly as pure functions so every metric is transparent and unit-tested.
- **Target remains strictly excluded:** `y.npy` is never imported or loaded in `src/cluster.py`.

### Tests (`tests/test_cluster.py`, 10 tests, all passing)
- Self-written inertia matches exact hand calculation and `KMeans.inertia_` (`pytest.approx`).
- Subsample silhouette matches `sklearn.metrics.silhouette_score` and handles single-cluster and singleton-cluster edge cases without division by zero.
- Inertia strictly decreases as $k$ increases on synthetic multi-cluster data.
- Self-written ARI and Hungarian-aligned agreement are symmetric, bounded, near zero on independent random labels, invariant to arbitrary cluster ID permutations, and match `adjusted_rand_score`.
- `fit_kmeans` recovers well-separated synthetic blobs (`ARI = 1.0`) and produces identical labels under the same random seed.
- Rectangular contingency tables (unequal cluster counts) and constant zero matrices execute cleanly.
- Invalid inputs (`k <= 0`, `k > n_samples`, centroid dimension mismatch, unequal label lengths) raise `ValueError`.
- End-to-end `main()` writes row-aligned `labels.npy` and non-empty CSV/PDF artifacts.

### Limitations & caveats to mention
- **Exploratory description, not proof of natural categories:** K-means partitions any continuous descriptor space into $k$ convex cells assuming roughly spherical, comparable-variance clusters. Moderate silhouette scores (~0.29–0.38) and continuous scatter clouds indicate overlapping chemical gradients rather than isolated islands; Stage 3.5 tests whether these boundaries survive bootstrap resampling, and Stage 3.6 tests whether they carry physical significance for `critical_temp`.
- **2D projection caveat:** `pca_clusters.pdf` and `pca_clusters_grid.pdf` display PC1 vs PC2 (49.8% of total variance); clusters that appear adjacent in 2D also separate along PC3–PC12.

### Figures/tables for the paper
- `k_selection.pdf`: justifies `CHOSEN_K` using elbow, silhouette, and seed/preprocessing agreement curves side by side (Methods/Results).
- `pca_clusters_grid.pdf` & `pca_clusters.pdf`: illustrate how partitions evolve across $k \in \{2, 3, 5\}$ and display the final $k = 5$ clusters in PC1–PC2 space (Results).
- `k1_k2_crosstab.pdf` (or `k1_k2_crosstab.csv`): demonstrates strong diagonal correspondence between PCA (K2) and full scaled (K1) clusterings (Results/Robustness).

### For paper
**Continuous manifold vs. isolated islands:**
- Moderate silhouette scores (~0.29–0.38) tell that superconductors do not sit in completely disconnected, empty-space islands; instead, they occupy a continuous chemical descriptor space with denser regions and gradients. k-means always partitions any dataset into $k$ Voronoi cells, so the clusters are exploratory partitions (useful summaries of broad material regimes) rather than proof of rigid, discrete natural categories.  
**Combining Criteria + Physical Features for Choosing $k$**
- Geometric separation (silhouette) and compactness (elbow) do not give a single sharp cutoff on a continuous manifold, to justify CHOSEN_K using multiple complementary lenses rather than one number.
**Stability & Preprocessing Agreement (ARI / Crosstab):**
- Even on a continuous space, some boundaries are reproducible (k = 2, 3, 5 achieve $\text{ARI} \approx 1.0$ across seeds and between PCA and full scaled features), whereas others (k = 4, 6) fracture unpredictably.  
**Physical / Chemical Interpretability (PC Loadings & Feature Profiles):**
- Choosing between the stable candidates ($k=2$, $k=3$, or $k=5$) comes down to what physical distinctions each split captures:
- PC1 (~40% variance): Compositional spread (range/std/entropy of ionization energy and atomic radius—single/similar elements vs. complex multi-element compounds).
- PC2 (~10% variance): Fusion heat spread and mean atomic radius (distinguishing different elemental types within multi-element materials).
- PC3 (entropy features): How evenly elements are mixed in the formula.
- Practical takeaway : Instead of claiming "the data naturally has 5 clusters," state: "Because silhouette scores (0.29–0.38) and a gradual elbow indicate a continuous descriptor space rather than isolated blobs, we select $k$ by combining geometric metrics with partition stability (seed and K1–K2 ARI $\approx 1.0$) and physical interpretability along the leading principal components".

---

## 3.5 stability — DONE

**Feeds paper sections:** Methods (robustness check), Results (stability), Limitations.

### What it is for
K-means returns $k$ groups whether or not the data contains any. This stage re-runs the
clustering under small changes and measures how far the grouping moves from the reference
partition ($k = 5$, `labels.npy`). If the groups fall apart when the setup is nudged, they
are not a safe basis for the Tc test in 3.6.

### How to reproduce
```bash
python -m src.cluster   # 3.4 and 3.5 run in one pass -> results/cluster/
```
Implemented in the "3.5 Stability check" section of `src/cluster.py`, reusing
`compute_ari`, `compute_agreement`, `build_crosstab` and `fit_kmeans` from 3.4.

### Outputs (`results/cluster/`)
| File | Content | Used by |
|---|---|---|
| `stability.csv` | One row per run: variant, repeat, ARI, Hungarian-matched accuracy (243 rows) | Results table |
| `stability_summary.csv` | Per variant: mean, std, 2.5–97.5 percentile interval, verdict | Results table |
| `cluster_stability.csv` | Per cluster: mean Jaccard, interval, verdict, size, **and the same figures for the null** (`null_mean`, `null_lo_2.5`, `beats_null`) | Results table |
| `stability.pdf` | Left: ARI per variant. Right: per-cluster Jaccard | paper figure |

### What was done
| Variation | What changed | Repeats |
|---|---|---|
| `seed` | Different random starting centroids | 20 |
| `K1_vs_K2` | 81 scaled features instead of the 12 PCA scores | 20 |
| `bootstrap` | Rows resampled with replacement — the only variation that perturbs the **data** | 100 |
| `pca_components` | PCA cut at 80% / 95% as well as 90% | 3 |
| `null_bootstrap` | Same bootstrap on column-shuffled data, which has **no** joint structure | 100 |

Interpretation bands were fixed in the code before the run (`ARI_BANDS`, `JACCARD_BANDS`).
Because a bootstrap sample repeats some rows and drops ≈ 37%, the fitted centroids are used
to relabel the full matrix, so ARI always compares two labelings of the same 15,170 objects.

### Results
| Variant | mean ARI | std | 2.5% | 97.5% |
|---|---|---|---|---|
| `seed` | 0.9787 | 0.0646 | 0.7896 | 1.0000 |
| `K1_vs_K2` | 0.9869 | 0.0450 | 0.8909 | 0.9971 |
| `bootstrap` | 0.9638 | 0.0661 | 0.7852 | 0.9961 |
| `pca_components` | 0.9926 | 0.0110 | 0.9809 | 0.9999 |
| **`null_bootstrap`** | **0.9617** | 0.0109 | 0.9369 | 0.9778 |

| Cluster | n | mean Jaccard | **2.5%** | mean silhouette | share $s<0$ | **beats null?** |
|---|---|---|---|---|---|---|
| C0 | 1,852 | 0.878 | **0.251** | 0.062 | 24.7% | no |
| C1 | 1,491 | 0.948 | 0.660 | 0.363 | 0.0% | no |
| C2 | 3,442 | 0.959 | 0.797 | 0.165 | 5.8% | no |
| C3 | 2,251 | 0.912 | **0.418** | 0.133 | 6.8% | no |
| **C4** | **6,134** | **0.994** | **0.963** | **0.469** | **0.0%** | **yes** |

Null reference (same bootstrap on shuffled data): mean Jaccard **0.970**, worst 2.5% **0.934**.
By the mean, all five read "highly stable". Against the null, only C4 clears both bars.

### The null baseline is the main result
**Structureless shuffled data scored as high as the real data (ARI 0.9617 vs 0.9638).** A
smooth featureless cloud has no competing structure, so k-means slices it the same way every
time — stability is maximal precisely where there is nothing to find. Real data has genuine
competing dense regions, so boundary materials switch sides when the sample changes.

Consequences for the write-up:
- **"The clusters are stable, therefore the families are real" is not a valid sentence.** High
  ARI shows the procedure is reproducible, nothing more.
- The pre-declared ARI bands label the null "excellent" too. They are reported as declared,
  with the note that they do not separate anything on this data.
- Only the **per-cluster Jaccard against the null** discriminates: **C4 is the one cluster that
  beats noise** (`beats_null`). C0, C1 and C3 are *less* stable than noise; C2 is level with it.
- The informative column is the **2.5% lower bound**, not the mean: C0 keeps as little as a
  quarter of its members across resamples and C3 under half, while C4 never falls below 0.96.

### What it says about earlier decisions
| Decision | Verdict |
|---|---|
| Merge repeated materials (3.1) | **Necessary.** The bootstrap is only valid if each row is one independent material |
| PCA cut at 90% (3.3) | **Good, and it does not matter** — 7 / 12 / 17 components give ARI 0.981–1.000 |
| `n_init = 20` (3.4) | **Fine**, and confirmed to be the easy check we predicted (seed ARI 0.979) |
| ARI as the headline stability score | **Insufficient alone** — same answer on real and fake data |
| Predicting C0 would be weakest | **Confirmed** — recorded before the run from its silhouette (0.062, a quarter of its points negative); worst 2.5% Jaccard at 0.251 |
| Predicting C1 would be solid | **Partly wrong** — good silhouette (0.363, no negative points) but weak 2.5% Jaccard (0.660). Silhouette and stability do not always agree |
| Choice of $k = 5$ | **Unaffected.** Stability cannot separate $k$ values here; the k-selection argument stands as it is |

### Limitations & caveats to mention
- Stability measures reproducibility, not validity. The null baseline supports the existing
  "exploratory partition, not natural categories" framing rather than contradicting it.
- The pre-declared ARI bands rate the structureless null "excellent", so those thresholds do not
  transfer to 12-dimensional data of this kind.
- Near-identical doped compositions remain separate rows (3.1), so the bootstrap intervals are
  mildly optimistic.
- **No unit tests yet** for the 3.5 functions, unlike stages 3.1–3.4.

### Notes for 3.6
- **C4 (6,134 materials) is the only group that beats the noise baseline; C0 and C3 are the
  least stable.** Weight the
  interpretation accordingly — a Tc difference in C0 is weak evidence because its membership moves.
- Stability does **not** address the `number_of_elements` confound. Element count is a fixed
  property, so groups tracking it are stable for an uninteresting reason. 3.6 must still test
  within element-count strata.
- Worth a sensitivity check: repeat the Tc test using only C1, C2 and C4.

### Figures/tables for the paper
- `stability.pdf`: the two panels together make the argument — agreement is high everywhere
  including the null (left), and only C4 separates from noise per cluster (right).
- `stability_summary.csv` and `cluster_stability.csv` as Results tables.

---

## 3.6 stats_tests — DONE

**Feeds paper sections:** Methods (tests), Results (effect sizes), Discussion, Limitations.

### What it is for
Test whether the five groups differ in critical temperature, and by how much. The difficulty
is known in advance: `number_of_elements` predicts Tc on its own (Spearman **0.699**,
`tests_table.csv`) and every top PC1 loading in `pca_info.json` is a spread statistic, which
element count mechanically drives — so an unstratified test is significant before it is run. Every test
below was fixed in `src/stats_tests.py` before any Tc-by-cluster number was computed.

### How to reproduce
```bash
python -m src.stats_tests   # reads clean.csv, X_pca.npy, labels.npy, y.npy -> results/stats/
```
`y.npy` is loaded here and nowhere earlier. Self-written: `kruskal_h`, `holm`,
`epsilon_squared`, `dunn_test`, `median_diff_ci`, `stratified_permutation`.

### Outputs (`results/stats/`)
| File | Content |
|---|---|
| `tests_table.csv` | Per test: statistic, raw and corrected p, effect size, CI, n, tier |
| `strata_table.csv` | Per element-count stratum: materials and clusters present |
| `cluster_tc_profile.csv` | Per cluster: n, median/mean Tc, quartiles, typical element count |
| `tc_by_cluster.pdf` | Tc per cluster, ordered by median |
| `tc_by_cluster_stratified.pdf` | **Key figure:** the same comparison inside each element-count stratum |

### What was done
Strata are element counts clipped to 2–7 (thin tails folded in). All are large enough to
permute within: **2,272 / 2,873 / 2,605 / 4,347 / 2,273 / 800**, carrying 3–5 clusters each
(`strata_table.csv`).
Fixed in advance: α = 0.05, Holm correction, 10,000 permutations, 2,000 bootstrap draws,
ε² bands 0.01 / 0.06 / 0.14.

### Results
| Tier | Test | Effect size | p |
|---|---|---|---|
| primary | Stratified permutation (within element count) | **ε² = 0.200** large | **1/10,001** |
| primary | Mann-Whitney, C4 vs rest | 0.705 rank-biserial; median gap 48–52 K | < 1e-300 |
| secondary | Kruskal-Wallis, unstratified | **ε² = 0.632** large | < 1e-300 |
| sensitivity | Stratified, stable clusters only (C1, C2, C4) | ε² = 0.066 medium | 1/10,001 |
| sensitivity | Stratified, core points only (14,420 of 15,170) | ε² = 0.178 large | 1/10,001 |
| context | Spearman, `number_of_elements` vs Tc | ρ = 0.699 | < 1e-300 |

No permutation out of 10,000 reached the observed statistic, so the permutation p is reported
as **p = 1/10,001 ≈ 1.0 × 10⁻⁴**, its floor — not as zero.

| Cluster | n | median Tc | typical elements | 3.5 verdict |
|---|---|---|---|---|
| C2 | 3,442 | 3.5 K | 2 | region |
| C3 | 2,251 | 7.7 K | 4 | fails the null baseline |
| C0 | 1,852 | 7.9 K | 4 | fails the null baseline |
| **C4** | **6,134** | **56.5 K** | 5 | **only cluster beating the null** |
| C1 | 1,491 | 73.0 K | 6 | region |

Tc order and element-count order are the same order. Dunn's test: **nine of ten pairs differ;
the exception is C0 vs C3** (median gap 0.2 K, CI −0.9 to +1.1, p = 0.23).

### The headline is a bracket, not a number
**ε² = 0.632 with no control, ε² = 0.200 with full control.** Report both as bounds rather
than quoting either alone:
- **0.632 is an upper bound.** It credits the clustering with everything, including all the
  variance that is really element count.
- **0.200 is a lower bound.** Stratifying removes *all* variance shared with element count,
  including variance the clusters may legitimately share with it, so it under-credits them.

The true contribution lies between. What is safe to state is the direction and scale: much of
the apparent effect is element count, a real remainder survives full control, and that
remainder is substantial.

### Limitations & caveats to mention
- **"No families exist" is too strong.** The features are summary statistics of elemental
  properties, with no crystal structure, no lattice, no doping position. The defensible claim is
  that **in this representation there are no separated groups**. Chemically real families may
  exist and be invisible here.
- **C0 vs C3 is convergent evidence, not proof.** Weakest cluster shape (3.4,
  `cluster_silhouette.csv`: 0.062 and 0.133), collapse under resampling (3.5,
  `cluster_stability.csv`) and equal Tc (3.6) all agree, but two genuinely distinct families can
  share a critical temperature. State it as three independent indications pointing the same way,
  not as a demonstration.
- **Effective sample size is below 15,170.** Repeated measurements were merged in 3.1, but
  near-duplicates — one element swapped along a doping series — remain separate rows. The
  permutation test builds its null correctly regardless; the independence assumption is still soft.
- Stratifying uses element count as a proxy for compositional complexity; it does not control
  for anything else the clusters encode.

### Notes for 3.7 and the write-up
- Lead with the **null-benchmark result from 3.5**, then this bracket. The methodological finding
  is stronger than the effect itself.
- C4 is the headline cluster: the only one beating the noise baseline *and* clearly the hottest.
- Do not write "the groups differ in Tc (p < 0.001), so we found families". Write the bracket,
  the surviving remainder, and the representation caveat.

### Figures/tables for the paper
- `tc_by_cluster_stratified.pdf` — the argument in one picture: inside every element-count
  stratum, C1 and C4 still sit above C0, C2 and C3.
- `tests_table.csv` and `cluster_tc_profile.csv` as Results tables.
- Plain-language companion: `step_3.6_results.pdf` (not a paper asset).
