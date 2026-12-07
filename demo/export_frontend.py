"""Build the frontend data files from the pipeline outputs: `python -m demo.export_frontend`.

Writes to demo/frontend/data/:
  materials.json  compact parallel arrays for the scatter/search (f, c, t, pf, pn, x, y, n)
  summary.json    every number the pages show, read from the pipeline outputs
  examples.json   curated well-known superconductors [{id, short, long}]
Rounding happens here only; demo/out/materials.json keeps full precision.
"""
import json
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import numpy as np
import pandas as pd

from demo.export import MODEL, SOURCES
from demo.names import EXAMPLES

ROOT = Path(__file__).resolve().parents[1]
FRONT_DATA = ROOT / "demo/frontend/data"
MAX_BYTES = 800_000

# every input -> the Snakemake rule that produces it
INPUTS = {
    "demo/out/materials.json": "demo_export",
    "demo/out/results.json": "demo_regression",
    "demo/out/scenarios.csv": "demo_regression",
    "demo/out/strata.csv": "demo_regression",
    "results/data/X_pca.npy": "preprocess",
    "results/cluster/labels.csv": "cluster",
    "results/cluster/stability_summary.csv": "cluster",
    "results/cluster/cluster_stability.csv": "cluster",
    "results/stats/cluster_tc_profile.csv": "stats_tests",
    "results/stats/tests_table.csv": "stats_tests",
    "results/preprocess/pca_info.json": "preprocess",
}
TESTS = {"kruskal": "Kruskal-Wallis (not stratified)",
         "stratified": "stratified permutation (within element count)"}


def half_up(v, digits, noise=6):
    """Round half up: 89.85 -> 89.9 (Python's round gives 89.8). Float noise past 6 places is
    dropped first, so a median stored as 7.449999999999999 rounds as the 7.45 it is."""
    return float(Decimal(repr(round(float(v), noise) if noise else float(v))).quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP))


def check_inputs(root=ROOT):
    missing = [f"{p} (produced by Snakemake rule '{r}')" for p, r in INPUTS.items() if not (root / p).exists()]
    if missing:
        sys.exit("missing pipeline output(s), run `snakemake --cores 1`:\n  " + "\n  ".join(missing))


def load_inputs(root=ROOT):
    check_inputs(root)
    doc = json.loads((root / "demo/out/materials.json").read_text())
    return doc["materials"], np.load(root / "results/data/X_pca.npy"), pd.read_csv(root / "results/cluster/labels.csv")


def build_compact(materials, pca, labels):
    n = len(materials)
    if [m["id"] for m in materials] != list(range(n)):
        raise ValueError("material ids are not 0..N-1 in order")
    if pca.shape[0] != n or len(labels) != n:
        raise ValueError(f"row counts differ: materials {n}, X_pca {pca.shape[0]}, labels {len(labels)}")
    clusters = [m["cluster"] for m in materials]
    if clusters != labels["cluster"].tolist():
        raise ValueError("labels.csv does not match the cluster of each material in demo/out/materials.json")
    return {"f": [m["formula"] for m in materials],
            "c": clusters,
            "t": [half_up(m["tc_real"], 1) for m in materials],
            "pf": [half_up(m["pred_familiar"], 1) for m in materials],
            "pn": [half_up(m["pred_new_family"], 1) for m in materials],
            "x": [half_up(v, 2, None) for v in pca[:, 0]],
            "y": [half_up(v, 2, None) for v in pca[:, 1]],
            "n": {str(m["id"]): m["name"] for m in materials if m.get("name")}}


def build_examples(materials):
    out = []
    for i, formula, short, long in EXAMPLES:
        if materials[i]["formula"] != formula:
            raise ValueError(f"example {short}: id {i} is {materials[i]['formula']}, expected {formula}")
        out.append({"id": i, "short": short, "long": long})
    return out


def _rows(df, cols):
    return [{c: (v.item() if hasattr(v, "item") else v) for c, v in r.items()} for r in df[cols].to_dict("records")]


def build_summary(root=ROOT):
    res = json.loads((root / "demo/out/results.json").read_text())
    sc = pd.read_csv(root / "demo/out/scenarios.csv")
    st = pd.read_csv(root / "demo/out/strata.csv")
    prof = pd.read_csv(root / "results/stats/cluster_tc_profile.csv").sort_values("cluster")
    stab = pd.read_csv(root / "results/cluster/stability_summary.csv").set_index("variant")
    cstab = pd.read_csv(root / "results/cluster/cluster_stability.csv").sort_values("cluster")
    tests = pd.read_csv(root / "results/stats/tests_table.csv").set_index("test")
    pca = json.loads((root / "results/preprocess/pca_info.json").read_text())

    def one(data, split, model):
        r = sc[(sc.data == data) & (sc.split == split) & (sc.model == model)].iloc[0]
        return {"r2": float(r.r2), "mae_K": float(r.mae_K)}

    gb = st[st.model == MODEL]
    return {
        "model": MODEL,
        "familiar": one("cleaned", "random", MODEL),
        "new_family": one("cleaned", "leave_cluster_out", MODEL),
        "baseline_element_count": one("cleaned", "random", "element_count_baseline"),
        "models": {"random": {m: one("cleaned", "random", m) for m in sc.model.unique()},
                   "leave_cluster_out": {m: one("cleaned", "leave_cluster_out", m) for m in sc.model.unique()}},
        "leakage": {"raw_random": {**one("raw", "random", MODEL),
                                   "test_rows_with_training_twin": float(
                                       sc[(sc.data == "raw") & (sc.split == "random")].iloc[0]
                                       .test_rows_with_training_twin)},
                    "raw_grouped": {**one("raw", "grouped", MODEL),
                                    "test_rows_with_training_twin": float(
                                        sc[(sc.data == "raw") & (sc.split == "grouped")].iloc[0]
                                        .test_rows_with_training_twin)}},
        "strata": _rows(gb.rename(columns={"tc_std_K": "tc_std"}), ["stratum", "n", "r2", "mae_K", "tc_std"]),
        "r2_by_element_count": {str(r.stratum): float(r.r2) for r in gb.itertuples()},
        "clusters": _rows(prof, ["cluster", "n", "median_tc", "mean_tc", "q25", "q75", "median_elements"]),
        "stability": {"bootstrap": float(stab.loc["bootstrap", "mean"]),
                      "null_bootstrap": float(stab.loc["null_bootstrap", "mean"]),
                      "clusters": _rows(cstab, ["cluster", "mean", "null_mean", "beats_null"])},
        "tc_effect": {"kruskal_wallis": float(tests.loc[TESTS["kruskal"], "effect_size"]),
                      "stratified_permutation": float(tests.loc[TESTS["stratified"], "effect_size"])},
        "pca": {k: pca[k] for k in ("n_components", "variance_explained", "pc1_pc2_variance")},
        "cleaning": {"n_raw": res["n_raw"], "n_cleaned": res["n_cleaned"]},
        "n_raw": res["n_raw"], "n_cleaned": res["n_cleaned"],
        "sources": SOURCES,
    }


def write(out_dir=FRONT_DATA, root=ROOT):
    materials, pca, labels = load_inputs(root)
    compact = build_compact(materials, pca, labels)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    blob = json.dumps(compact, separators=(",", ":"), ensure_ascii=False)
    if len(blob.encode()) > MAX_BYTES:
        raise ValueError(f"compact materials.json is {len(blob.encode())} bytes, limit {MAX_BYTES}")
    (out_dir / "materials.json").write_text(blob)
    (out_dir / "summary.json").write_text(json.dumps(build_summary(root), indent=1))
    (out_dir / "examples.json").write_text(json.dumps(build_examples(materials), ensure_ascii=False))
    return out_dir


if __name__ == "__main__":
    d = write()
    for p in sorted(d.glob("*.json")):
        print(f"{p.relative_to(ROOT)}  {p.stat().st_size:,} bytes")
