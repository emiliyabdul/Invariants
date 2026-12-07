"""Build demo/out/materials.json: one record per cleaned material, served by demo/api.py.

Every prediction is out-of-fold (the model never saw that material):
  pred_familiar    random 5-fold split   - the number a paper would report
  pred_new_family  the material's whole k-means cluster held out - a family the model never saw
Requires: demo.regression already run (demo/out/), results/data/labels.npy (src.cluster).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from demo.names import material_name
from demo.formulas import (ELEMENTS, composition, element_columns, load_formulas, pretty_formula,
                           verify_alignment)
from src.load_clean import TARGET, clean, load_raw

ROOT = Path(__file__).resolve().parents[1]
MODEL = "gradient_boosting"
SOURCES = ["Hamidieh (2018), Comput. Mater. Sci. 154, 346-354",
           "UCI Superconductivty Data, dataset 464, CC BY 4.0",
           "Meredig et al. (2018), Mol. Syst. Des. Eng. (leave-one-cluster-out CV)"]


def attach_formulas(raw, formulas, cleaned):
    """Per cleaned material: its formulas, the element composition and every raw Tc measurement.

    Cleaning merges raw rows that share a feature vector, so grouping raw by features (same
    first-appearance order) must reproduce the cleaned rows; anything else raises.
    """
    feats = [c for c in cleaned.columns if c != TARGET]
    gid = raw.groupby(feats, sort=False).ngroup().to_numpy()
    first = raw.groupby(gid, sort=True)[feats].first().to_numpy(float)
    if len(first) != len(cleaned) or not np.allclose(first, cleaned[feats].to_numpy(float)):
        raise ValueError("cleaned rows do not line up with raw feature groups")
    cols = element_columns(formulas)
    out = []
    for g in range(len(cleaned)):
        idx = np.flatnonzero(gid == g)
        names = list(dict.fromkeys(pretty_formula(f) for f in formulas["material"].iloc[idx]))
        out.append({"formulas": names,
                    "elements": composition(formulas.iloc[idx[0]], cols),
                    "tc_measurements": sorted(raw[TARGET].iloc[idx].astype(float).tolist())})
    return out


def build_summary(out_dir, n_raw, n_cleaned):
    sc = pd.read_csv(out_dir / "scenarios.csv")
    st = pd.read_csv(out_dir / "strata.csv")

    def pick(split, model=MODEL, data="cleaned"):
        r = sc[(sc.data == data) & (sc.split == split) & (sc.model == model)].iloc[0]
        return {"r2": round(float(r.r2), 4), "mae_K": round(float(r.mae_K), 3)}

    return {
        "model": MODEL, "n_raw": n_raw, "n_cleaned": n_cleaned,
        "familiar": pick("random"),
        "new_family": pick("leave_cluster_out"),
        "baseline_element_count": pick("random", "element_count_baseline"),
        "r2_by_element_count": {r.stratum: round(float(r.r2), 4)
                                for r in st[st.model == MODEL].itertuples()},
        "sources": SOURCES,
    }


def build(raw_path, formulas_path, out_dir, labels_path):
    out_dir = Path(out_dir)
    raw = load_raw(raw_path)
    formulas = load_formulas(formulas_path)
    verify_alignment(raw, formulas)
    cleaned, _ = clean(raw)
    meta = attach_formulas(raw, formulas, cleaned)
    labels = np.load(labels_path)
    oof = pd.read_csv(out_dir / "oof_predictions.csv")
    if not (len(labels) == len(oof) == len(cleaned)):
        raise ValueError("labels / oof_predictions / cleaned row counts differ; rerun demo.regression")
    if not np.allclose(oof["actual"], cleaned[TARGET]):
        raise ValueError("oof_predictions.csv is not in clean.csv row order; rerun demo.regression")

    materials = []
    for i, m in enumerate(meta):
        real = float(cleaned[TARGET].iloc[i])
        fam, new = float(oof[MODEL].iloc[i]), float(oof[f"{MODEL}_new_family"].iloc[i])
        materials.append({
            "id": i, "formula": m["formulas"][0], "name": material_name(m["formulas"], m["elements"]), "formulas": m["formulas"],
            "elements": m["elements"], "n_elements": int(cleaned[ELEMENTS].iloc[i]),
            "cluster": int(labels[i]), "tc_real": real, "tc_measurements": m["tc_measurements"],
            "pred_familiar": round(fam, 3), "pred_new_family": round(new, 3),
            "error_familiar": round(fam - real, 3), "error_new_family": round(new - real, 3)})
    doc = {"summary": build_summary(out_dir, len(raw), len(cleaned)), "materials": materials}
    (out_dir / "materials.json").write_text(json.dumps(doc))
    return doc


def main(raw_path, formulas_path, out_dir, labels_path):
    doc = build(raw_path, formulas_path, out_dir, labels_path)
    mats = doc["materials"]
    print(json.dumps(doc["summary"], indent=2))
    print("materials:", len(mats), "| with >1 formula:", sum(len(m["formulas"]) > 1 for m in mats))
    for m in mats[:3]:
        print({k: m[k] for k in ("id", "formula", "cluster", "tc_real", "pred_familiar", "pred_new_family")})


if __name__ == "__main__":
    args = sys.argv[1:] or [ROOT / "data/raw/train.csv", ROOT / "data/raw/unique_m.csv",
                            ROOT / "demo/out", ROOT / "results/data/labels.npy"]
    main(*args)
