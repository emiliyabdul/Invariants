import json

import numpy as np
import pandas as pd
import pytest

from src.figures import FIGURES, TABLES, escape, main, to_md, to_tex


def test_escape_latex_specials():
    assert escape("lo_2.5 & 5%") == r"lo\_2.5 \& 5\%"


def test_to_tex_shape_and_nan():
    df = pd.DataFrame({"k": [2, 3], "silhouette": [0.37561, np.nan]})
    tex = to_tex(df)
    assert tex.startswith(r"\begin{tabular}{ll}")
    assert r"2 & 0.3756 \\" in tex
    assert r"3 & -- \\" in tex  # NaN becomes a dash, never the string "nan"


def test_to_md_shape_and_nan():
    df = pd.DataFrame({"k": [2, 3], "silhouette": [0.37561, np.nan]})
    lines = to_md(df).splitlines()
    assert lines[0] == "| k | silhouette |"
    assert lines[2] == "| 2 | 0.3756 |"
    assert lines[3] == "| 3 | -- |"


def test_missing_outputs_raise(tmp_path):
    with pytest.raises(FileNotFoundError):
        main(tmp_path, tmp_path / "paper")


@pytest.fixture
def fake_results(tmp_path):
    """A results/ tree holding every file figures.py reads, with known numbers."""
    r = tmp_path / "results"
    for src in FIGURES:
        (r / src).parent.mkdir(parents=True, exist_ok=True)
        (r / src).write_bytes(b"%PDF-1.4 fake")
    for src, (_, cols) in TABLES.items():
        (r / src).parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({c: [1.0] for c in (cols or ["a"])}).to_csv(r / src, index=False)
    pd.DataFrame({"step": ["load_raw"], "rows_removed": [0], "cols_removed": [0],
                  "detail": ["21263 rows x 82 columns"]}).to_csv(r / "logs/cleaning_log.csv", index=False)
    (r / "eda").mkdir(parents=True, exist_ok=True)
    pd.Series({"share_pairs_abs_r_gt_0.8": 0.0512}, name="value").to_csv(r / "eda/eda_summary.csv")
    (r / "preprocess/pca_info.json").write_text(json.dumps(
        {"n_rows": 15170, "n_features": 81, "n_components": 12, "variance_explained": 0.9086}))
    (r / "cluster/cluster_info.json").write_text(json.dumps(
        {"chosen_k": 5, "silhouette": 0.2926, "k1_k2_ari": 0.997}))
    pd.DataFrame({"variant": ["bootstrap", "null_bootstrap"], "n_repeats": [100, 100], "mean": [0.9638, 0.9617],
                  "std": [0.1, 0.1], "lo_2.5": [0.7, 0.9], "hi_97.5": [1.0, 1.0], "verdict": ["excellent"] * 2}
                 ).to_csv(r / "cluster/stability_summary.csv", index=False)
    tests = ["stratified permutation (within element count)", "Kruskal-Wallis (not stratified)",
             "stratified permutation, stable clusters only", "Spearman correlation"]
    pd.DataFrame({"tier": ["x"] * 4, "test": tests, "comparison": ["x"] * 4,
                  "effect_size": [0.2002, 0.6321, 0.0658, 0.6993], "effect": ["x"] * 4,
                  "p_corrected": [1e-4] * 4, "ci_low": [np.nan] * 4, "ci_high": [np.nan] * 4}
                 ).to_csv(r / "stats/tests_table.csv", index=False)
    return r


def test_main_writes_every_artefact(fake_results, tmp_path):
    out = tmp_path / "paper"
    main(fake_results, out)
    manifest = pd.read_csv(out / "manifest.csv")
    assert len(manifest) == len(FIGURES) + len(TABLES) + 1
    assert all((out / f).exists() for f in manifest["paper_file"])
    numbers = (out / "numbers.tex").read_text()
    assert r"\newcommand{\nMaterials}{15,170}" in numbers
    assert r"\newcommand{\epsStratified}{0.200}" in numbers
    assert r"\newcommand{\ariNull}{0.962}" in numbers
    assert r"\newcommand{\pairsAbsRAboveEight}{5.1}" in numbers
    assert "| nMaterials | 15,170 |" in (out / "numbers.md").read_text()
