# raw CSV -> load_clean -> eda
#                     \-> preprocess -> cluster -> stats_tests -> demo_regression -> demo_export -> demo_export_frontend -> all
# Rules stay thin: each one calls functions in src/ or demo/.

FRONT = "demo/frontend/data"

rule all:
    input:
        f"{FRONT}/materials.json", f"{FRONT}/summary.json", f"{FRONT}/examples.json",
        "results/eda/eda_summary.csv", "results/stats/tests_table.csv"

# train.csv is the same file as the Kaggle copy (identical sha256), from the UCI release: no credentials needed
rule download_train:
    output: "data/raw/train.csv"
    shell: "python -c \"from demo.formulas import download_uci; download_uci('train.csv', '{output}')\""

rule load_clean:
    input: "data/raw/train.csv"
    output: "results/data/clean.csv", "results/logs/cleaning_log.csv"
    shell: "python -m src.load_clean"

rule eda:
    input: "results/data/clean.csv"
    output: "results/eda/eda_summary.csv", "results/eda/feature_describe.csv"
    shell: "python -m src.eda"

rule preprocess:
    input: "results/data/clean.csv"
    output: "results/data/X_scaled.npy", "results/data/X_pca.npy", "results/data/y.npy",
            "results/preprocess/pca_info.json"
    shell: "python -m src.preprocess"

rule cluster:
    input: "results/data/X_pca.npy", "results/data/X_scaled.npy"
    output: "results/data/labels.npy", "results/cluster/labels.csv", "results/cluster/stability_summary.csv",
            "results/cluster/cluster_stability.csv"
    shell: "python -m src.cluster"

rule stats_tests:
    input: "results/data/clean.csv", "results/data/X_pca.npy", "results/data/labels.npy", "results/data/y.npy"
    output: "results/stats/tests_table.csv", "results/stats/cluster_tc_profile.csv"
    shell: "python -m src.stats_tests"

# Formulas are not in the Kaggle file: the original UCI release (CC BY 4.0) has them. Never committed.
rule formulas:
    output: "data/raw/unique_m.csv"
    shell: "python -c \"from demo.formulas import download_formulas; download_formulas('{output}')\""

rule demo_regression:
    input: "data/raw/train.csv", "results/data/labels.npy"
    output: "demo/out/scenarios.csv", "demo/out/strata.csv", "demo/out/oof_predictions.csv", "demo/out/results.json"
    shell: "python -m demo.regression"

rule demo_export:
    input: "data/raw/train.csv", "data/raw/unique_m.csv", "demo/out/oof_predictions.csv",
           "demo/out/scenarios.csv", "demo/out/strata.csv", "results/data/labels.npy"
    output: "demo/out/materials.json"
    shell: "python -m demo.export"

rule demo_export_frontend:
    input: "demo/out/materials.json", "demo/out/results.json", "demo/out/scenarios.csv", "demo/out/strata.csv",
           "results/data/X_pca.npy", "results/cluster/labels.csv", "results/cluster/stability_summary.csv",
           "results/cluster/cluster_stability.csv", "results/stats/cluster_tc_profile.csv",
           "results/stats/tests_table.csv", "results/preprocess/pca_info.json"
    output: f"{FRONT}/materials.json", f"{FRONT}/summary.json", f"{FRONT}/examples.json"
    shell: "python -m demo.export_frontend"
