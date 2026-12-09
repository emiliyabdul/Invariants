# Snakefile — Invariants capstone, stage 3.7
#
# One command rebuilds everything from the raw data:
#     snakemake --cores 1
#
#   raw CSV -> load_clean -> eda
#                  |
#                  +-> preprocess -> cluster (3.4 + 3.5 stability) -> stats_tests -+
#                  |                                                                |
#                  +------------------------------------> figures_tables -> all ----+
#
# Design rule: every rule only calls a module in src/ with explicit paths.
# No analysis logic lives here, so this file is a description of dependencies,
# not a second implementation. Every output is listed file by file, so Snakemake
# knows exactly what each stage owns and re-runs only what changed. Each rule also
# lists its own src/ module as an input, so editing a module re-runs that stage
# and everything downstream of it.

RAW   = "data/raw/train.csv"
DATA  = "results/data"
LOGS  = "results/logs"
EDA   = "results/eda"
PRE   = "results/preprocess"
CLU   = "results/cluster"
STATS = "results/stats"
PAPER = "results/paper"


rule all:
    input:
        f"{PAPER}/manifest.csv",
        f"{PAPER}/numbers.tex",
        f"{PAPER}/numbers.md",


# --- data ------------------------------------------------------------------
# Skipped automatically when data/raw/train.csv already exists.
rule download:
    output:
        RAW,
    shell:
        "python -m src.download_data {output}"


# --- 3.1 ------------------------------------------------------------------
rule load_clean:
    input:
        raw=RAW,
        code="src/load_clean.py",
    output:
        clean=f"{DATA}/clean.csv",
        log=f"{LOGS}/cleaning_log.csv",
        sens=f"{LOGS}/sensitivity.csv",  # written next to the log by main()
    shell:
        "python -m src.load_clean {input.raw} {output.clean} {output.log}"


# --- 3.2 ------------------------------------------------------------------
rule eda:
    input:
        clean=f"{DATA}/clean.csv",
        code="src/eda.py",
    output:
        f"{EDA}/target_distribution.pdf",
        f"{EDA}/feature_scales.pdf",
        f"{EDA}/feature_distributions.pdf",
        f"{EDA}/correlation_matrix.pdf",
        f"{EDA}/eda_summary.csv",
        f"{EDA}/feature_describe.csv",
    params:
        out=EDA,
    shell:
        "python -m src.eda {input.clean} {params.out}"


# --- 3.3 ------------------------------------------------------------------
rule preprocess:
    input:
        clean=f"{DATA}/clean.csv",
        code="src/preprocess.py",
    output:
        scaled=f"{DATA}/X_scaled.npy",
        pca=f"{DATA}/X_pca.npy",
        y=f"{DATA}/y.npy",
        fig=f"{PRE}/pca_variance.pdf",
        info=f"{PRE}/pca_info.json",
    params:
        data=DATA,
        fig=PRE,
    shell:
        "python -m src.preprocess {input.clean} {params.data} {params.fig}"


# --- 3.4 + 3.5 --------------------------------------------------------------
# cluster.main() runs the k sweep and then run_stability() in one invocation,
# so the labels 3.5 attacks are the labels 3.4 just wrote. One rule, two stages.
# Note: y.npy is deliberately NOT an input here — Tc stays quarantined until 3.6.
rule cluster:
    input:
        pca=f"{DATA}/X_pca.npy",
        scaled=f"{DATA}/X_scaled.npy",
        code="src/cluster.py",
    output:
        # 3.4
        f"{DATA}/labels.npy",
        f"{CLU}/labels.csv",
        f"{CLU}/k_metrics.csv",
        f"{CLU}/k1_k2_crosstab.csv",
        f"{CLU}/cluster_info.json",
        f"{CLU}/cluster_silhouette.csv",
        f"{CLU}/k_selection.pdf",
        f"{CLU}/pca_clusters.pdf",
        f"{CLU}/k1_k2_crosstab.pdf",
        f"{CLU}/pca_clusters_grid.pdf",
        # 3.5
        f"{CLU}/stability.csv",
        f"{CLU}/stability_summary.csv",
        f"{CLU}/cluster_stability.csv",
        f"{CLU}/stability.pdf",
    params:
        data=DATA,
        out=CLU,
    shell:
        "python -m src.cluster {input.pca} {input.scaled} {params.data} {params.out}"


# --- 3.6 ------------------------------------------------------------------
rule stats_tests:
    input:
        clean=f"{DATA}/clean.csv",
        pca=f"{DATA}/X_pca.npy",
        labels=f"{DATA}/labels.npy",
        y=f"{DATA}/y.npy",  # the first and only rule that reads the target
        code="src/stats_tests.py",
    output:
        f"{STATS}/tests_table.csv",
        f"{STATS}/cluster_tc_profile.csv",
        f"{STATS}/strata_table.csv",
        f"{STATS}/tc_by_cluster.pdf",
        f"{STATS}/tc_by_cluster_stratified.pdf",
    params:
        out=STATS,
    shell:
        "python -m src.stats_tests {input.clean} {input.pca} {input.labels} {input.y} {params.out}"


# --- 3.7 ------------------------------------------------------------------
# Collects the figures the paper cites, turns the result CSVs into LaTeX tables,
# and writes numbers.tex so every number quoted in the text comes from the code.
rule figures_tables:
    input:
        rules.load_clean.output,
        rules.eda.output,
        rules.preprocess.output,
        rules.cluster.output,
        rules.stats_tests.output,
        code="src/figures.py",
    output:
        manifest=f"{PAPER}/manifest.csv",
        numbers=f"{PAPER}/numbers.tex",
        numbers_md=f"{PAPER}/numbers.md",
    params:
        results="results",
        out=PAPER,
    shell:
        "python -m src.figures {params.results} {params.out}"
