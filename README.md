# Invariants

Do superconducting materials fall into natural families by their features, are those families stable,
and do they differ in critical temperature?

## Setup

```bash
conda env create -f environment.yml
```

## Reproduce

```bash
snakemake --cores 1
```

## Layout

```
Snakefile          raw data -> every figure, one command
data/raw/train.csv raw data (not committed)
src/               load_clean, eda, preprocess, cluster, stats_tests, figures
tests/             pytest tests
results/           generated only; never edited by hand
```
## Data link
https://www.kaggle.com/datasets/munumbutt/superconductor-dataset

## Overview (full details in `PAPER.md`)

- **3.1 Data Loading & Cleaning (`src/load_clean.py`):**
  - Started from 21,263 rows and 81 numeric elemental features from the UCI Superconductivity dataset (`critical_temp` as target).
  - Removed 66 exact duplicates and merged 8,401 repeated measurements of identical formulas using median $T_c$ (verified via median-vs-mean sensitivity checks), yielding **15,170 unique materials**.
  - Flagged 3,440 extreme values ($|z| > 4$ across 8.9% of materials) without deleting them, preserving chemically unusual compounds while logging every step.

- **3.2 Exploratory Data Analysis (`src/eda.py`):**
  - Identified a strongly skewed, bimodal $T_c$ distribution (37% below 10 K, 17% at 70–100 K), motivating non-parametric rank and permutation tests over ANOVA.
  - Found feature standard deviations spanning a ~14,500× range and strong within-property correlations, justifying standardization and dimensionality reduction.

- **3.3 Preprocessing (`src/preprocess.py`):**
  - Isolated `critical_temp` (`y.npy`) from all clustering inputs to prevent circularity.
  - Standardized all 81 features (`X_scaled.npy`, Option K1) and reduced them via PCA (fixed 90% variance threshold) to **12 orthogonal components** capturing 90.9% of variance (`X_pca.npy`, Option K2), driven mainly by compositional spread (PC1), element type/fusion heat (PC2), and mixing entropy (PC3).

- **3.4 K-Means Clustering (`src/cluster.py`):**
  - Swept $k \in [2, 10]$ using inertia, subsample silhouette, seed agreement, and K1-vs-K2 alignment, ruling out unstable splits at $k = 4$ and $k = 6$.
  - Selected **$k = 5$** (silhouette = 0.293, seed $\text{ARI} \approx 1.00$, K1-vs-K2 $\text{ARI} = 0.997$) as the finest reproducible resolution across compositional axes, partitioning the dataset into five groups (C0–C4).

- **3.5 Stability & Null Benchmarking (`src/cluster.py`):**
  - Tested partition robustness across 20 random seeds ($\text{ARI} = 0.979$), full vs. PCA feature spaces ($\text{ARI} = 0.987$), PCA variance thresholds (80%/90%/95%, $\text{ARI} = 0.993$), and 100 bootstrap resamples ($\text{ARI} = 0.964$).
  - Compared bootstrap results against 100 column-shuffled null datasets ($\text{ARI} = 0.962$): global ARI cannot distinguish real clusters from smooth noise, whereas per-cluster Jaccard analysis reveals that **Cluster C4** ($n = 6,134$) is the only group beating the null baseline (2.5% lower bound $0.963$ vs. $0.934$ null).

- **3.6 Statistical Testing (`src/stats_tests.py`):**
  - Controlled for the strong `number_of_elements` confound ($\rho = 0.699$ with $T_c$) using a 10,000-draw stratified permutation test within element-count strata (2–7 elements).
  - Established an effect-size bracket of **$\varepsilon^2 = 0.200$** (stratified lower bound) to **$\varepsilon^2 = 0.632$** (unstratified upper bound, $p = 1/10{,}001$), confirming substantial $T_c$ separation beyond element count alone, with stable Cluster C4 reaching a median $T_c$ of **56.5 K** versus **3.5–7.9 K** in low-$T_c$ groups.

- **3.7 Reproducible Paper Assets (`src/figures.py`, `Snakefile`):**
  - Automated the entire workflow end-to-end with Snakemake and verified every stage with `pytest`, exporting all publication figures, formatted tables, and LaTeX number macros directly from code.

## Contribution table

| Member | Contribution |
|--------|--------------|
| Kanan Karimli | Project layout; data download; data cleaning, EDA and preprocessing (3.1–3.3) with their tests; median/mean and z-threshold sensitivity checks; notes for these stages in `PAPER.md` |
| Sugra Abbasova | K-means clustering (3.4): k sweep, metrics and plots in `src/cluster.py` with tests; `PAPER.md` updates; pinned environment versions; MIT license |
| Emiliya Abdulhalimova | Initial repository setup; stability analysis (3.5) in `src/cluster.py`; statistical tests (3.6) in `src/stats_tests.py`, including the effect-size fix; tests in `tests/test_stats.py` and the stability tests in `tests/test_cluster.py`; stability and statistics notes in `PAPER.md` |
| Faig Amrahov | Pipeline and paper outputs (3.7): `Snakefile`, `src/figures.py`, `tests/test_figures.py` (code generated with Claude, then integrated, run and checked); `.gitignore` update |
| Eljan Aliyev | Added and updated the LaTeX report (`Report_Paper.tex`); uploaded the paper figures; added the dataset link to this README |
| Javad Mammadzada | Data analysis; search for relevant materials; evaluation of methods; contribution to the statistics tests |