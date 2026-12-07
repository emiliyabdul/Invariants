"""Regression demo: when does a high R^2 mislead?

Three checks, all out-of-fold, all on the same model family:
  1. leakage   raw rows, random split vs split grouped by material vs cleaned data
  2. baseline  full 81-feature model vs a lookup on number_of_elements alone
  3. strata    overall R^2 vs R^2 inside each element-count stratum

Outputs (demo/out/): scenarios.csv, strata.csv, oof_predictions.csv, results.json, *.pdf
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold, KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.load_clean import TARGET, clean, load_raw
from src.preprocess import SEED

ROOT = Path(__file__).resolve().parents[1]
N_SPLITS = 5
ELEMENTS = "number_of_elements"
STRATA = range(2, 8)  # same clip as stats_tests: counts outside 2-7 fold into the ends


class ElementCountBaseline:
    """Predicts the training mean Tc for each element count; knows nothing else."""

    def fit(self, X, y):
        counts = pd.Series(np.asarray(X)[:, 0]).clip(min(STRATA), max(STRATA))
        self.means_ = pd.Series(np.asarray(y)).groupby(counts.values).mean()
        self.default_ = float(np.mean(y))
        return self

    def predict(self, X):
        counts = pd.Series(np.asarray(X)[:, 0]).clip(min(STRATA), max(STRATA))
        return counts.map(self.means_).fillna(self.default_).to_numpy()


MODELS = {
    "gradient_boosting": lambda: HistGradientBoostingRegressor(random_state=SEED),
    "random_forest": lambda: RandomForestRegressor(n_estimators=100, n_jobs=-1, random_state=SEED),
    "ridge": lambda: make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
    "element_count_baseline": ElementCountBaseline,
}


def material_groups(df):
    """One id per distinct feature vector: rows with identical features are the same material."""
    feats = [c for c in df.columns if c != TARGET]
    return df.groupby(feats, sort=False).ngroup().to_numpy()


def make_splits(kind, n, groups=None, seed=SEED, n_splits=N_SPLITS):
    if kind == "random":
        return list(KFold(n_splits, shuffle=True, random_state=seed).split(np.arange(n)))
    if kind == "grouped":
        return list(GroupKFold(n_splits).split(np.arange(n), groups=groups))
    raise ValueError(f"unknown split kind: {kind}")


def oof_predict(make_model, X, y, splits):
    """Out-of-fold prediction: every row is predicted by a model that never saw it."""
    pred = np.full(len(y), np.nan)
    for tr, te in splits:
        pred[te] = make_model().fit(X[tr], y[tr]).predict(X[te])
    assert not np.isnan(pred).any()
    return pred


def leaked_fraction(splits, groups):
    """Share of test rows whose material also sits in the training fold."""
    hit = total = 0
    for tr, te in splits:
        seen = set(groups[tr])
        hit += sum(g in seen for g in groups[te])
        total += len(te)
    return hit / total


def scenario_table(raw, cleaned, cluster_labels=None, seed=SEED):
    """Rows: (data, split, model) -> R^2, MAE, share of test rows with a training twin."""
    rows, preds = [], {}
    setups = [
        ("raw", "random", raw),
        ("raw", "grouped", raw),
        ("cleaned", "random", cleaned),
    ]
    if cluster_labels is not None:
        setups.append(("cleaned", "leave_cluster_out", cleaned))
    for data, kind, df in setups:
        X = df[[ELEMENTS] + [c for c in df.columns if c not in (TARGET, ELEMENTS)]].to_numpy(float)
        y = df[TARGET].to_numpy(float)
        groups = np.asarray(cluster_labels) if kind == "leave_cluster_out" else material_groups(df)
        splits = make_splits("grouped" if kind == "leave_cluster_out" else kind, len(df), groups, seed)
        leak = leaked_fraction(splits, groups)
        for name, make_model in MODELS.items():
            p = oof_predict(make_model, X, y, splits)
            rows.append({"data": data, "split": kind, "model": name, "n": len(df),
                         "r2": r2_score(y, p), "mae_K": mean_absolute_error(y, p),
                         "test_rows_with_training_twin": leak})
            preds[(data, kind, name)] = p
    return pd.DataFrame(rows), preds


def strata_table(y, pred, elements, model):
    """R^2 over everything, then inside each element-count stratum."""
    counts = pd.Series(elements).clip(min(STRATA), max(STRATA)).to_numpy()
    out = [{"model": model, "stratum": "all", "n": len(y), "r2": r2_score(y, pred),
            "mae_K": mean_absolute_error(y, pred), "tc_std_K": float(np.std(y))}]
    for k in STRATA:
        m = counts == k
        out.append({"model": model, "stratum": str(k), "n": int(m.sum()),
                    "r2": r2_score(y[m], pred[m]), "mae_K": mean_absolute_error(y[m], pred[m]),
                    "tc_std_K": float(np.std(y[m]))})
    return pd.DataFrame(out)


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def plot_scenarios(table, out):
    setups = [("raw", "random", "raw, random split"), ("raw", "grouped", "raw, grouped by material"),
              ("cleaned", "random", "cleaned, one row per material")]
    if (table.split == "leave_cluster_out").any():
        setups.append(("cleaned", "leave_cluster_out", "unseen cluster held out"))
    models = [("random_forest", "#c0392b"), ("gradient_boosting", "#2c7fb8")]
    x = np.arange(len(setups))
    fig, ax = plt.subplots(figsize=(10, 4))
    for i, (m, color) in enumerate(models):
        r2 = [table[(table.data == d) & (table.split == s) & (table.model == m)].r2.iloc[0]
              for d, s, _ in setups]
        ax.bar_label(ax.bar(x + (i - 0.5) * 0.38, r2, 0.38, label=m, color=color), fmt="%.3f")
    ax.set_xticks(x, [lbl for *_, lbl in setups])
    ax.set(ylabel="out-of-fold R$^2$", ylim=(0, 1), title="Same models, three ways of scoring them")
    ax.legend(frameon=False, loc="lower right")
    ax.tick_params(axis="x", labelsize=8)
    _style(ax)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def plot_strata(strata, out):
    full = strata[(strata.model == "gradient_boosting")]
    base = strata[(strata.model == "element_count_baseline")]
    x = np.arange(len(full))
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(x - 0.2, full.r2, 0.4, label="81-feature model", color="#2c7fb8")
    ax.bar(x + 0.2, base.r2, 0.4, label="element count only", color="#999999")
    ax.set_xticks(x, full.stratum)
    ax.set(xlabel="number of elements (all = overall)", ylabel="R$^2$ inside the group",
           title="High overall R$^2$, much lower inside each group")
    ax.legend(frameon=False)
    _style(ax)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def plot_predictions(y, pred, elements, out):
    fig, ax = plt.subplots(figsize=(5.5, 5))
    sc = ax.scatter(y, pred, c=np.clip(elements, 2, 7), s=4, alpha=0.5, cmap="viridis")
    lim = [0, max(y.max(), pred.max())]
    ax.plot(lim, lim, color="black", lw=0.8)
    ax.set(xlabel="actual Tc (K)", ylabel="predicted Tc (K)", title="Cleaned data, grouped out-of-fold")
    fig.colorbar(sc, ax=ax, label="number of elements")
    _style(ax)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def main(raw_path, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw = load_raw(raw_path)
    cleaned, _ = clean(raw)
    labels_path = ROOT / "results/data/labels.npy"  # from src.cluster; optional
    labels = np.load(labels_path) if labels_path.exists() else None
    if labels is not None and len(labels) != len(cleaned):
        raise ValueError(f"{labels_path} has {len(labels)} labels, cleaned data has {len(cleaned)} rows")
    table, preds = scenario_table(raw, cleaned, labels)
    table.to_csv(out_dir / "scenarios.csv", index=False)

    y = cleaned[TARGET].to_numpy(float)
    elements = cleaned[ELEMENTS].to_numpy(float)
    strata = pd.concat([strata_table(y, preds[("cleaned", "random", m)], elements, m)
                        for m in MODELS], ignore_index=True)
    strata.to_csv(out_dir / "strata.csv", index=False)

    oof = pd.DataFrame({"actual": y, "elements": elements.astype(int)})
    for m in MODELS:
        oof[m] = preds[("cleaned", "random", m)]
    if labels is not None:  # prediction made with the material's whole cluster held out
        oof["cluster"] = labels
        oof["gradient_boosting_new_family"] = preds[("cleaned", "leave_cluster_out", "gradient_boosting")]
    oof.to_csv(out_dir / "oof_predictions.csv", index=False)

    plot_scenarios(table, out_dir / "scenarios.pdf")
    plot_strata(strata, out_dir / "strata.pdf")
    plot_predictions(y, oof["gradient_boosting"].to_numpy(), elements, out_dir / "predictions.pdf")

    (out_dir / "results.json").write_text(json.dumps({
        "seed": SEED, "n_splits": N_SPLITS, "n_raw": len(raw), "n_cleaned": len(cleaned),
        "scenarios": table.to_dict("records"), "strata": strata.to_dict("records"),
    }, indent=2))
    pd.set_option("display.width", 200)
    print(table.round(4).to_string(index=False))
    print(strata[strata.model != "ridge"].round(4).to_string(index=False))


if __name__ == "__main__":
    args = sys.argv[1:] or [ROOT / "data/raw/train.csv", ROOT / "demo/out"]
    main(*args)
