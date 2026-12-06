"""Stage 3.7: gather every figure and table the paper cites into results/paper/.

Nothing here computes a result. It copies the figures the paper uses under stable
names, turns the result CSVs into tables (Markdown and LaTeX), and writes every number
quoted in the text to numbers.md / numbers.tex, so the paper cannot drift from the code.
Which figures and tables the paper uses is decided in FIGURES and TABLES below.
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

# source under results/  ->  file name in results/paper/figures/
FIGURES = {
    "eda/target_distribution.pdf": "fig_target_distribution.pdf",
    "eda/feature_scales.pdf": "fig_feature_scales.pdf",
    "eda/correlation_matrix.pdf": "fig_correlation_matrix.pdf",
    "preprocess/pca_variance.pdf": "fig_pca_variance.pdf",
    "cluster/k_selection.pdf": "fig_k_selection.pdf",
    "cluster/pca_clusters.pdf": "fig_pca_clusters.pdf",
    "cluster/k1_k2_crosstab.pdf": "fig_k1_k2_crosstab.pdf",
    "cluster/stability.pdf": "fig_stability.pdf",
    "stats/tc_by_cluster.pdf": "fig_tc_by_cluster.pdf",
    "stats/tc_by_cluster_stratified.pdf": "fig_tc_stratified.pdf",
}

# source under results/  ->  (table name in results/paper/tables/, columns to keep or None for all)
TABLES = {
    "logs/cleaning_log.csv": ("tab_cleaning", ["step", "rows_removed", "cols_removed"]),
    "cluster/k_metrics.csv": ("tab_k_metrics", None),
    "cluster/cluster_silhouette.csv": ("tab_cluster_silhouette", None),
    "cluster/stability_summary.csv": ("tab_stability",
                                      ["variant", "n_repeats", "mean", "std", "lo_2.5", "hi_97.5", "verdict"]),
    "cluster/cluster_stability.csv": ("tab_cluster_stability",
                                      ["cluster", "n", "mean", "lo_2.5", "null_mean", "null_lo_2.5", "beats_null"]),
    "stats/cluster_tc_profile.csv": ("tab_tc_profile", None),
    "stats/tests_table.csv": ("tab_tests",
                              ["tier", "test", "comparison", "effect_size", "effect", "p_corrected", "ci_low", "ci_high"]),
}

# files headline_numbers() reads, besides the tables above
NUMBER_SOURCES = ["eda/eda_summary.csv", "preprocess/pca_info.json", "cluster/cluster_info.json"]

LATEX_SPECIAL = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$",
                 "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}"}


def escape(text):
    """Make a string safe to place inside a LaTeX table."""
    return "".join(LATEX_SPECIAL.get(ch, ch) for ch in str(text))


def cell(value, digits=4):
    """Format one table cell: floats to significant digits, NaN as a dash."""
    if isinstance(value, (float, np.floating)):
        return "--" if np.isnan(value) else f"{value:.{digits}g}"
    return escape(value)


def to_tex(df, digits=4):
    """A booktabs tabular for df (needs \\usepackage{booktabs} in the paper)."""
    lines = [rf"\begin{{tabular}}{{{'l' * df.shape[1]}}}", r"\toprule",
             " & ".join(escape(c) for c in df.columns) + r" \\", r"\midrule"]
    lines += [" & ".join(cell(v, digits) for v in row) + r" \\" for row in df.itertuples(index=False)]
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    return "\n".join(lines)


def to_md(df, digits=4):
    """A Markdown (pipe) table for df, with the same cell formatting as to_tex."""
    def md_cell(v):
        if isinstance(v, (float, np.floating)):
            return "--" if np.isnan(v) else f"{v:.{digits}g}"
        return str(v).replace("|", "\\|")
    lines = ["| " + " | ".join(str(c) for c in df.columns) + " |",
             "|" + "---|" * df.shape[1]]
    lines += ["| " + " | ".join(md_cell(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines) + "\n"


def check_sources(results):
    """Fail with the full list of missing files rather than on the first one."""
    needed = list(FIGURES) + list(TABLES) + NUMBER_SOURCES
    missing = [s for s in needed if not (results / s).exists()]
    if missing:
        raise FileNotFoundError(f"missing pipeline outputs under {results}: {missing}")


def headline_numbers(results):
    """Every number the paper quotes in running text, read from the pipeline's own outputs."""
    log = pd.read_csv(results / "logs/cleaning_log.csv").set_index("step")
    pca = json.loads((results / "preprocess/pca_info.json").read_text())
    clu = json.loads((results / "cluster/cluster_info.json").read_text())
    stab = pd.read_csv(results / "cluster/stability_summary.csv").set_index("variant")
    tests = pd.read_csv(results / "stats/tests_table.csv").set_index("test")
    eda = pd.read_csv(results / "eda/eda_summary.csv", index_col=0)["value"]
    return {
        "nRaw": f"{int(log.loc['load_raw', 'detail'].split()[0]):,}",
        "nMaterials": f"{pca['n_rows']:,}",
        "nFeatures": str(pca["n_features"]),
        "pairsAbsRAboveEight": f"{100 * eda['share_pairs_abs_r_gt_0.8']:.1f}",
        "nComponents": str(pca["n_components"]),
        "varExplained": f"{100 * pca['variance_explained']:.1f}",
        "chosenK": str(clu["chosen_k"]),
        "silhouette": f"{clu['silhouette']:.3f}",
        "kOneKTwoARI": f"{clu['k1_k2_ari']:.3f}",
        "ariBootstrap": f"{stab.loc['bootstrap', 'mean']:.3f}",
        "ariNull": f"{stab.loc['null_bootstrap', 'mean']:.3f}",
        "epsNaive": f"{tests.loc['Kruskal-Wallis (not stratified)', 'effect_size']:.3f}",
        "epsStratified": f"{tests.loc['stratified permutation (within element count)', 'effect_size']:.3f}",
        "epsStable": f"{tests.loc['stratified permutation, stable clusters only', 'effect_size']:.3f}",
        "rhoElements": f"{tests.loc['Spearman correlation', 'effect_size']:.2f}",
    }


def main(results_dir, out_dir):
    results, out = Path(results_dir), Path(out_dir)
    check_sources(results)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    (out / "tables").mkdir(parents=True, exist_ok=True)

    manifest = []
    for src, name in FIGURES.items():
        shutil.copy(results / src, out / "figures" / name)
        manifest.append({"kind": "figure", "source": src, "paper_file": f"figures/{name}"})
    for src, (name, cols) in TABLES.items():
        df = pd.read_csv(results / src)
        df = df[cols] if cols else df
        (out / "tables" / f"{name}.md").write_text(to_md(df))
        (out / "tables" / f"{name}.tex").write_text(to_tex(df))
        manifest.append({"kind": "table", "source": src, "paper_file": f"tables/{name}.md"})

    numbers = headline_numbers(results)
    tex = ["% generated by src/figures.py — do not edit, re-run snakemake"]
    tex += [rf"\newcommand{{\{k}}}{{{v}}}" for k, v in numbers.items()]
    (out / "numbers.tex").write_text("\n".join(tex) + "\n")
    md = ["<!-- generated by src/figures.py — do not edit, re-run snakemake -->",
          "| name | value |", "|---|---|"] + [f"| {k} | {v} |" for k, v in numbers.items()]
    (out / "numbers.md").write_text("\n".join(md) + "\n")
    manifest.append({"kind": "numbers", "source": "several", "paper_file": "numbers.md"})

    pd.DataFrame(manifest).to_csv(out / "manifest.csv", index=False)
    print(pd.DataFrame(manifest).to_string(index=False))
    print("\n".join(tex))


if __name__ == "__main__":
    args = sys.argv[1:] or [ROOT / "results", ROOT / "results/paper"]
    main(*args)
