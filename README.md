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

## Contribution table

| Member | Contribution |
|--------|--------------|
| Kanan Karimli | Project layout; data download; data cleaning, EDA and preprocessing (3.1–3.3) with their tests; median/mean and z-threshold sensitivity checks; notes for these stages in `PAPER.md` |
| Sugra Abbasova | K-means clustering (3.4): k sweep, metrics and plots in `src/cluster.py` with tests; `PAPER.md` updates; pinned environment versions; MIT license |
| Emiliya Abdulhalimova | Initial repository setup; stability analysis (3.5) in `src/cluster.py`; statistical tests (3.6) in `src/stats_tests.py`, including the effect-size fix; tests in `tests/test_stats.py` and the stability tests in `tests/test_cluster.py`; stability and statistics notes in `PAPER.md` |
| Faig Amrahov | Pipeline and paper outputs (3.7): `Snakefile`, `src/figures.py`, `tests/test_figures.py` (code generated with Claude, then integrated, run and checked); `.gitignore` update |
| Eljan Aliyev | Added and updated the LaTeX report (`Report_Paper.tex`); uploaded the paper figures; added the dataset link to this README |
| Javad Mammadzada | Data analysis; search for relevant materials; evaluation of methods; contribution to the statistics tests |