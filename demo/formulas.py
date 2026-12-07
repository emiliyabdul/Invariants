"""Chemical formulas for the demo: UCI `unique_m.csv`, row-aligned with `train.csv`.

The Kaggle mirror ships only train.csv. The original UCI release (dataset 464, CC BY 4.0)
adds unique_m.csv: formula + per-element counts for the same 21,263 materials. The row order
is not documented, so `verify_alignment` checks it instead of assuming it.
"""
import io
import re
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from src.load_clean import TARGET

ROOT = Path(__file__).resolve().parents[1]
UCI_ZIP = "https://archive.ics.uci.edu/static/public/464/superconductivty+data.zip"
MEMBER = "unique_m.csv"
ELEMENTS = "number_of_elements"
NON_ELEMENT_COLS = (TARGET, "material")


def download_uci(member, dest):
    """Fetch the UCI zip and write only `member` (a named member: no path extraction)."""
    dest = Path(dest)
    with urllib.request.urlopen(UCI_ZIP, timeout=120) as r:
        data = r.read()
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(z.read(member))


def download_formulas(dest):
    download_uci(MEMBER, dest)


def element_columns(formulas):
    return [c for c in formulas.columns if c not in NON_ELEMENT_COLS]


def verify_alignment(raw, formulas):
    """Raise unless `formulas` describes the same materials as `raw`, row for row."""
    if len(raw) != len(formulas):
        raise ValueError(f"row count differs: train {len(raw)} vs formulas {len(formulas)}")
    if not np.allclose(raw[TARGET].to_numpy(float), formulas[TARGET].to_numpy(float)):
        raise ValueError("critical_temp differs between train.csv and unique_m.csv")
    n_el = (formulas[element_columns(formulas)].to_numpy(float) > 0).sum(axis=1)
    bad = int((n_el != raw[ELEMENTS].to_numpy()).sum())
    if bad:
        raise ValueError(f"{bad} rows where the formula's element count != {ELEMENTS}")


def load_formulas(path=ROOT / "data/raw/unique_m.csv"):
    path = Path(path)
    if not path.exists():
        download_formulas(path)
    return pd.read_csv(path)


def composition(row, cols):
    """{symbol: amount} for the elements present in one unique_m row."""
    return {c: float(row[c]) for c in cols if row[c] > 0}


def pretty_formula(name):
    """'Mg1B2' -> 'MgB2': drop the dataset's explicit 1 coefficients (kept: '10', '1.8', '0.1')."""
    return re.sub(r"(?<=[A-Za-z])1(?![\d.])", "", name)
